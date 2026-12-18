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

package endpoint

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
)

const SGLangDecisionPromptVersion = 1

// SGLangDecisionsResponse is the Decisions wire format served by SGLang.
type SGLangDecisionsResponse struct {
	Object              string                          `json:"object"`
	Model               string                          `json:"model"`
	PromptFormatVersion int                             `json:"prompt_format_version"`
	Answers             map[string]SGLangDecisionAnswer `json:"answers"`
	Usage               SGLangDecisionUsage             `json:"usage"`
}

type SGLangDecisionAnswer struct {
	Type           string             `json:"type"`
	Probabilities  map[string]float64 `json:"probabilities"`
	LabelMass      float64            `json:"label_mass"`
	Choice         *string            `json:"choice,omitempty"`
	Score          *float64           `json:"score,omitempty"`
	PromptTokenIDs []uint32           `json:"prompt_token_ids,omitempty"`
	LabelTokenIDs  []uint32           `json:"label_token_ids,omitempty"`
}

type SGLangDecisionUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	TotalTokens      int `json:"total_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	ReasoningTokens  int `json:"reasoning_tokens"`
}

type sglangDecisionsOptions struct {
	version              *int
	temperature          float64
	returnPromptTokenIDs bool
}

type sglangDecisionsWire struct {
	Input                json.RawMessage   `json:"input"`
	Images               json.RawMessage   `json:"images"`
	Model                json.RawMessage   `json:"model"`
	Questions            []json.RawMessage `json:"questions"`
	Temperature          json.RawMessage   `json:"temperature"`
	ChatTemplateKwargs   json.RawMessage   `json:"chat_template_kwargs"`
	PromptFormatVersion  *int              `json:"prompt_format_version"`
	ReturnPromptTokenIDs json.RawMessage   `json:"return_prompt_token_ids"`
}

func (d *DecisionRequest) parseSGLangDecisions(data []byte) error {
	d.questions = nil
	d.sglang = sglangDecisionControls{requestModel: "default"}
	var wire sglangDecisionsWire
	if err := decodeDecisionStrict(data, &wire); err != nil {
		return err
	}
	if !validSystemOneText(wire.Input, false, true) {
		return errors.New("input must be nonblank text, an object, or an array")
	}
	if len(wire.Questions) == 0 {
		return errors.New("questions must be a nonempty array")
	}
	if wire.Model != nil && (isNullDecisionValue(wire.Model) || json.Unmarshal(wire.Model, &d.sglang.requestModel) != nil) {
		return errors.New("model must be a string")
	}
	d.sglangDecisions = sglangDecisionsOptions{version: wire.PromptFormatVersion, temperature: 1}
	if raw := wire.Temperature; raw != nil {
		if isNullDecisionValue(raw) || json.Unmarshal(raw, &d.sglangDecisions.temperature) != nil || d.sglangDecisions.temperature <= 0 {
			return errors.New("temperature must be a finite number greater than zero")
		}
	}
	if raw := wire.ReturnPromptTokenIDs; raw != nil &&
		(isNullDecisionValue(raw) || json.Unmarshal(raw, &d.sglangDecisions.returnPromptTokenIDs) != nil) {
		return errors.New("return_prompt_token_ids must be a boolean")
	}
	if err := d.sglang.parse(sglangSystemOneRequest{
		chatOptions: wire.ChatTemplateKwargs, images: wire.Images}); err != nil {
		return err
	}

	d.Model = d.DefaultModel
	d.input = decisionText(wire.Input)
	d.questions = make([]decisionQuestion, 0, len(wire.Questions))
	seen := make(map[string]struct{}, len(wire.Questions))
	for i, raw := range wire.Questions {
		q, err := parseSGLangDecisionsQuestion(raw)
		if err != nil {
			return fmt.Errorf("questions[%d]: %w", i, err)
		}
		if _, ok := seen[q.id]; ok {
			return fmt.Errorf("question id %q repeats another question", q.id)
		}
		seen[q.id] = struct{}{}
		d.questions = append(d.questions, q)
	}
	return nil
}

type sglangDecisionQuestionWire struct {
	ID       string          `json:"id"`
	Type     string          `json:"type"`
	Question json.RawMessage `json:"question"`
}

type sglangDecisionOptionWire struct {
	Name        string          `json:"name"`
	Description json.RawMessage `json:"description"`
}

func parseSGLangDecisionsQuestion(raw json.RawMessage) (decisionQuestion, error) {
	var wire sglangDecisionQuestionWire
	q := decisionQuestion{prompt: string(raw)}
	if err := json.Unmarshal(raw, &wire); err != nil {
		return q, err
	}
	if strings.TrimSpace(wire.ID) == "" || !validSystemOneText(wire.Question, false, true) {
		return q, errors.New("id and question must be nonblank")
	}
	q.id = wire.ID
	q.kind = wire.Type
	switch q.kind {
	case "choice":
		var choice struct {
			sglangDecisionQuestionWire
			Options []sglangDecisionOptionWire `json:"options"`
		}
		if err := decodeDecisionStrict(raw, &choice); err != nil {
			return q, err
		}
		if len(choice.Options) < 2 || len(choice.Options) > 26 {
			return q, errors.New("choice requires 2 to 26 options")
		}
		names := make([]string, 0, len(choice.Options))
		q.values = make([]any, 0, len(choice.Options))
		for _, option := range choice.Options {
			if err := validateSGLangOptionName(option.Name, names); err != nil {
				return q, err
			}
			if !validSystemOneText(option.Description, true, false) {
				return q, errors.New("option description must be text, an object, or an array")
			}
			names = append(names, option.Name)
			q.values = append(q.values, option.Name)
		}
	case "score":
		var score struct {
			sglangDecisionQuestionWire
			Levels []json.RawMessage `json:"levels"`
		}
		if err := decodeDecisionStrict(raw, &score); err != nil {
			return q, err
		}
		if len(score.Levels) < 2 || len(score.Levels) > 10 {
			return q, errors.New("score requires 2 to 10 levels")
		}
		q.values = make([]any, 0, len(score.Levels))
		for i, level := range score.Levels {
			if !validSystemOneText(level, false, true) {
				return q, errors.New("score level must be nonblank text, an object, or an array")
			}
			q.values = append(q.values, strconv.Itoa(i))
		}
	case "yes_no":
		var yesNo struct {
			sglangDecisionQuestionWire
			Yes json.RawMessage `json:"yes"`
			No  json.RawMessage `json:"no"`
		}
		if err := decodeDecisionStrict(raw, &yesNo); err != nil {
			return q, err
		}
		if !validSystemOneText(yesNo.Yes, true, false) || !validSystemOneText(yesNo.No, true, false) {
			return q, errors.New("yes and no descriptions must be text, an object, or an array")
		}
		q.values = []any{"yes", "no"}
	default:
		return q, fmt.Errorf("unknown question type %q", q.kind)
	}
	return q, nil
}

func (d *DecisionRequest) validateSGLangDecisions() error {
	if err := d.sglang.validate("/v1/decisions", d.DefaultModel); err != nil {
		return err
	}
	if version := d.sglangDecisions.version; version != nil && *version != SGLangDecisionPromptVersion {
		return fmt.Errorf("prompt_format_version %d is not served, this server uses version %d", *version, SGLangDecisionPromptVersion)
	}
	return nil
}

func sglangDecisionLabelIDs(tok tokenizer.Tokenizer, prompt string, promptIDs []uint32, q decisionQuestion) ([]uint32, error) {
	ids := make([]uint32, 0, len(q.values))
	seen := make(map[uint32]struct{}, len(q.values))
	for i, option := range q.values {
		label := option.(string)
		if q.kind == "choice" {
			label = string(rune('A' + i))
		}
		id, err := sglangDecisionLabelID(tok, prompt, promptIDs, label)
		if err != nil {
			return nil, err
		}
		if _, ok := seen[id]; ok {
			return nil, fmt.Errorf("decision label %q must tokenize to a distinct token", label)
		}
		seen[id] = struct{}{}
		ids = append(ids, id)
	}
	return ids, nil
}

func sglangDecisionLabelID(tok tokenizer.Tokenizer, prompt string, promptIDs []uint32, label string) (uint32, error) {
	for _, separator := range []string{" ", ""} {
		tokens, _, err := tok.RenderText(prompt + separator + label)
		if err != nil {
			return 0, err
		}
		if len(tokens) == len(promptIDs)+1 && slices.Equal(tokens[:len(promptIDs)], promptIDs) {
			return tokens[len(promptIDs)], nil
		}
	}
	return 0, fmt.Errorf("decision label %q must extend the prompt by one token", label)
}

func sglangDecisionProbabilities(n int, temperature float64) []float64 {
	p := decisionProbabilities(n)
	if temperature == 1 {
		return p
	}
	// Subtract the top log weight before scaling to keep exponentiation bounded.
	top := p[0]
	total := 0.0
	for i := range p {
		p[i] = math.Exp(math.Log(p[i]/top) / temperature)
		total += p[i]
	}
	for i := range p {
		p[i] /= total
	}
	return p
}

func (d *DecisionRequest) SGLangDecisionsModel() string {
	return d.sglang.requestModel
}

func (d *DecisionRequest) SGLangDecisionsAnswers(contexts []ResponseContext) map[string]SGLangDecisionAnswer {
	answers := make(map[string]SGLangDecisionAnswer, len(d.questions))
	for i, q := range d.questions {
		p := sglangDecisionProbabilities(len(q.values), d.sglangDecisions.temperature)
		answer := SGLangDecisionAnswer{Type: q.kind, LabelMass: 1, Probabilities: make(map[string]float64, len(p))}
		score := 0.0
		for j, name := range q.values {
			answer.Probabilities[name.(string)] = p[j]
			score += float64(j) * p[j]
		}
		switch q.kind {
		case "choice":
			choice := q.values[0].(string)
			answer.Choice = &choice
		case "score":
			answer.Score = &score
		}
		if d.sglangDecisions.returnPromptTokenIDs {
			req := contexts[i].RequestContext().Request().(*DecisionRequest)
			answer.PromptTokenIDs = req.TokenizedPrompt().Tokens
			answer.LabelTokenIDs = req.sglangLabelIDs
		}
		answers[q.id] = answer
	}
	return answers
}
