/*
Copyright 2025 The llm-d-inference-sim Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// LoRA related structures and functions
package simulator

import (
	"encoding/json"
	"fmt"
	"slices"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/valyala/fasthttp"
)

type loadLoraRequest struct {
	LoraName    string `json:"lora_name"`
	LoraPath    string `json:"lora_path"`
	LoadInplace bool   `json:"load_inplace"`
}

type unloadLoraRequest struct {
	LoraName string `json:"lora_name"`
}

func (s *SimContext) getLoras() []string {
	loras := make([]string, 0)

	s.loraAdaptors.Range(func(key, _ any) bool {
		if lora, ok := key.(string); ok {
			loras = append(loras, lora)
		} else {
			s.logger.V(logging.WARN).Info("Stored LoRA is not a string", "value", key)
		}
		return true
	})

	return loras
}

// getLoraPath returns the filesystem path recorded for the given LoRA name.
// Falls back to the name when no path was supplied (a --lora-modules entry
// without a path, or the non-string sentinel values stored by some tests).
func (s *SimContext) getLoraPath(name string) string {
	raw, ok := s.loraAdaptors.Load(name)
	if !ok {
		return name
	}
	if path, ok := raw.(string); ok && path != "" {
		return path
	}
	return name
}

// loraRequestError is the 400 of a load or unload request vLLM rejects, typed
// InvalidUserInput where its other 400s are BadRequestError.
func loraRequestError(message string) *api.Error {
	err := api.NewError(message, fasthttp.StatusBadRequest, nil)
	err.Type = "InvalidUserInput"
	return &err
}

func (s *SimContext) LoadLoraAdaptor(body []byte) (string, *api.Error) {
	var req loadLoraRequest
	if err := json.Unmarshal(body, &req); err != nil {
		s.logger.Error(err, "failed to read and parse load lora request body")
		apiErr := api.NewError("failed to read and parse load lora request body, "+err.Error(),
			fasthttp.StatusBadRequest, nil)
		return "", &apiErr
	}

	if req.LoraName == "" || req.LoraPath == "" {
		return "", loraRequestError("Both 'lora_name' and 'lora_path' must be provided.")
	}
	if slices.Contains(s.Config().ServedModelNames, req.LoraName) {
		return "", loraRequestError(fmt.Sprintf("The lora adapter '%s' conflicts with a served base model.", req.LoraName))
	}

	if req.LoadInplace {
		s.loraAdaptors.Store(req.LoraName, req.LoraPath)
	} else if _, loaded := s.loraAdaptors.LoadOrStore(req.LoraName, req.LoraPath); loaded {
		return "", loraRequestError(fmt.Sprintf("The lora adapter '%s' has already been loaded. "+
			"If you want to load the adapter in place, set 'load_inplace' to True.", req.LoraName))
	}
	return fmt.Sprintf("Success: LoRA adapter '%s' added successfully.", req.LoraName), nil
}

func (s *SimContext) UnloadLoraAdaptor(body []byte) (string, *api.Error) {
	var req unloadLoraRequest
	if err := json.Unmarshal(body, &req); err != nil {
		s.logger.Error(err, "failed to read and parse unload lora request body")
		apiErr := api.NewError("failed to read and parse unload lora request body, "+err.Error(),
			fasthttp.StatusBadRequest, nil)
		return "", &apiErr
	}

	if req.LoraName == "" {
		return "", loraRequestError("'lora_name' needs to be provided to unload a LoRA adapter.")
	}
	if _, loaded := s.loraAdaptors.LoadAndDelete(req.LoraName); !loaded {
		apiErr := api.NewError(fmt.Sprintf("The lora adapter '%s' cannot be found.", req.LoraName),
			fasthttp.StatusNotFound, nil)
		return "", &apiErr
	}
	return fmt.Sprintf("Success: LoRA adapter '%s' removed successfully.", req.LoraName), nil
}

// LoadLoraAdaptor loads a LoRA adapter described by body and returns the success message.
func (s *Simulator) LoadLoraAdaptor(body []byte) (string, *api.Error) {
	return s.Context.LoadLoraAdaptor(body)
}

// UnloadLoraAdaptor unloads a LoRA adapter described by body and returns the success message.
func (s *Simulator) UnloadLoraAdaptor(body []byte) (string, *api.Error) {
	return s.Context.UnloadLoraAdaptor(body)
}

// requestLora returns the LoRA whose slot the request uses, or "" for the base
// model. It goes by the admission-time decision rather than the registry, so a
// LoRA unloaded mid-flight still has its slot taken and released consistently.
func requestLora(req api.Request) string {
	if req.IsModelLoRA() {
		return req.GetDisplayedModel()
	}
	return ""
}

// Checks if the LoRA adaptor is loaded
func (s *SimContext) loraIsLoaded(model string) bool {
	if model == "" {
		return true
	}

	s.loras.mux.RLock()
	defer s.loras.mux.RUnlock()

	_, ok := s.loras.loadedLoras[model]
	return ok
}

// Load the LoRA adaptor if possible. Return false if not.
func (s *SimContext) loadLora(model string) bool {
	if model == "" {
		return true
	}

	s.loras.mux.Lock()
	defer s.loras.mux.Unlock()

	// check if this LoRA is already loaded or within maxLoras slots
	_, ok := s.loras.loadedLoras[model]
	ok = ok || len(s.loras.loadedLoras) < s.loras.maxLoras
	if !ok {
		// if this LoRA is not loaded, and the number of loaded LoRAs reached
		// maxLoras, try to find a LoRA that is not in use, and unload it
		for lora, count := range s.loras.loadedLoras {
			if count == 0 {
				s.freeLoraID(lora)
				delete(s.loras.loadedLoras, lora)
				ok = true
				break
			}
		}
	}
	if ok {
		s.loras.loadedLoras[model]++
		s.assignLoraID(model)
	}
	return ok
}

// incrementLora increments the count of running requests using the model
// (if the model is a LoRA). Can be called only for loaded LoRAs (that are
// already in loras.loadedLoras)
func (s *SimContext) incrementLora(model string) {
	if model == "" {
		return
	}

	s.loras.mux.Lock()
	defer s.loras.mux.Unlock()
	s.loras.loadedLoras[model]++
}

// decrementLora decrements the count of running requests using the model
// (if the model is a LoRA)
func (s *SimContext) decrementLora(model string) {
	if model == "" {
		return
	}

	s.loras.mux.Lock()
	defer s.loras.mux.Unlock()

	s.loras.loadedLoras[model]--
	if s.loras.loadedLoras[model] <= 0 {
		// last usage of this LoRA
		common.WriteToChannel(s.loras.loraRemovable, 1, s.logger)
	}
}

// assignLoraID assigns the next free index to a lora if it doesn't already have one.
// Caller must hold s.loras.mux (called from loadLora which holds the write lock).
func (s *SimContext) assignLoraID(lora string) {
	for i, name := range s.loras.loraIDs {
		if name == lora {
			// the LoRA already has an assigned ID, no need to assign again
			return
		}
		if name == "" {
			// assign this free slot to the LoRA
			s.loras.loraIDs[i] = lora
			return
		}
	}
	// should't happen since loadLora checks maxLoras, but log just in case
	s.logger.Error(fmt.Errorf("no free index for LoRA %s", lora), "failed to assign index to LoRA")
}

// freeLoraID releases the index held by the given lora.
// Caller must hold s.loras.mux (called from loadLora which holds the write lock).
func (s *SimContext) freeLoraID(lora string) {
	for i, name := range s.loras.loraIDs {
		if name == lora {
			s.loras.loraIDs[i] = ""
			return
		}
	}
}

// GetLoraID returns the 1-based index for a loaded lora, or 0 if not loaded.
func (s *SimContext) GetLoraID(lora string) int {
	s.loras.mux.RLock()
	defer s.loras.mux.RUnlock()

	for i, name := range s.loras.loraIDs {
		if name == lora {
			return i + 1
		}
	}
	return 0
}
