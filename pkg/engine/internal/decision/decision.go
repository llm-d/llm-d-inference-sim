/*
Copyright 2026 The llm-d-inference-sim Authors.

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

// Package decision contains helpers shared by engine decision protocols.
package decision

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	kjson "sigs.k8s.io/json"
)

// JSON objects carry question and option order; a Go map would lose it.
type Field struct {
	Key   string
	Value json.RawMessage
}

func ParseObject(data []byte) ([]Field, error) {
	decoder := json.NewDecoder(bytes.NewReader(data))
	token, err := decoder.Token()
	if err != nil || token != json.Delim('{') {
		return nil, errors.New("must be an object")
	}
	var fields []Field
	seen := map[string]bool{}
	for decoder.More() {
		key, err := decoder.Token()
		if err != nil {
			return nil, err
		}
		name := key.(string)
		if seen[name] {
			return nil, fmt.Errorf("duplicate key %q", name)
		}
		seen[name] = true
		var value json.RawMessage
		if err := decoder.Decode(&value); err != nil {
			return nil, err
		}
		fields = append(fields, Field{Key: name, Value: value})
	}
	if _, err := decoder.Token(); err != nil {
		return nil, err
	}
	return fields, nil
}

func DecodeStrict(data []byte, value any) error {
	strictErrors, err := kjson.UnmarshalStrict(data, value, kjson.DisallowUnknownFields)
	if err != nil {
		return err
	}
	return errors.Join(strictErrors...)
}

func Text(raw json.RawMessage) string {
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return text
	}
	return string(raw)
}

func Confidence(probabilities []float64, labelMass float64) (int, float64) {
	top := slices.Index(probabilities, slices.Max(probabilities))
	return top, probabilities[top] * labelMass
}

// Synthetic descending weights preserve caller-supplied option order; they are
// not model probabilities.
func Probabilities(n int) []float64 {
	probabilities := make([]float64, n)
	total := 0.0
	for i := range probabilities {
		probabilities[i] = float64(n - i)
		total += probabilities[i]
	}
	for i := range probabilities {
		probabilities[i] /= total
	}
	return probabilities
}
