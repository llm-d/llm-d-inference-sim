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

package sglang

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/internal/decision"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
)

// SGLangDecisionPromptVersion is the prompt format version served by /v1/decisions.
const SGLangDecisionPromptVersion = 1

// SGLangDecisionsResponse is the Decisions wire format served by SGLang.
type SGLangDecisionsResponse struct {
	Object              string                `json:"object"`
	Model               string                `json:"model"`
	PromptFormatVersion int                   `json:"prompt_format_version"`
	Answers             SGLangDecisionAnswers `json:"answers"`
	Usage               SGLangDecisionUsage   `json:"usage"`
}

// SGLangDecisionAnswers encodes as a JSON object whose keys follow the order
// of the request's questions, the same way /v1/systemone answers are ordered.
type SGLangDecisionAnswers []SGLangDecisionAnswerEntry

type SGLangDecisionAnswerEntry struct {
	ID string `json:"-"`
	SGLangDecisionAnswer
}

func (a SGLangDecisionAnswers) MarshalJSON() ([]byte, error) {
	var buf bytes.Buffer
	buf.WriteByte('{')
	for i, entry := range a {
		if i > 0 {
			buf.WriteByte(',')
		}
		key, err := json.Marshal(entry.ID)
		if err != nil {
			return nil, err
		}
		value, err := json.Marshal(entry.SGLangDecisionAnswer)
		if err != nil {
			return nil, err
		}
		buf.Write(key)
		buf.WriteByte(':')
		buf.Write(value)
	}
	buf.WriteByte('}')
	return buf.Bytes(), nil
}

func (a *SGLangDecisionAnswers) UnmarshalJSON(data []byte) error {
	fields, err := decision.ParseObject(data)
	if err != nil {
		return err
	}
	answers := make(SGLangDecisionAnswers, 0, len(fields))
	for _, field := range fields {
		var answer SGLangDecisionAnswer
		if err := json.Unmarshal(field.Value, &answer); err != nil {
			return err
		}
		answers = append(answers, SGLangDecisionAnswerEntry{ID: field.Key, SGLangDecisionAnswer: answer})
	}
	*a = answers
	return nil
}

// ByID looks up an answer by its question ID.
func (a SGLangDecisionAnswers) ByID(id string) (SGLangDecisionAnswer, bool) {
	for _, entry := range a {
		if entry.ID == id {
			return entry.SGLangDecisionAnswer, true
		}
	}
	return SGLangDecisionAnswer{}, false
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

type sglangDecisionsWire struct {
	Input                json.RawMessage   `json:"input"`
	Images               json.RawMessage   `json:"images"`
	Model                json.RawMessage   `json:"model"`
	Questions            []json.RawMessage `json:"questions"`
	Temperature          json.RawMessage   `json:"temperature"`
	ChatTemplateKwargs   json.RawMessage   `json:"chat_template_kwargs"`
	PromptFormatVersion  *int              `json:"prompt_format_version"`
	ReturnPromptTokenIDs json.RawMessage   `json:"return_prompt_token_ids"`
	ReadKwargs           json.RawMessage   `json:"read_kwargs"`
}

// decisionsProtocol implements SGLang's POST /v1/decisions protocol.
type decisionsProtocol struct {
	questions   []decisionQuestion
	input       string
	sglang      sglangDecisionControls
	servedModel string

	temperature          float64
	returnPromptTokenIDs bool
	version              *int
}

func newDecisionsProtocol() endpoint.DecisionProtocol { return &decisionsProtocol{} }

func (d *decisionsProtocol) QuestionCount() int { return len(d.questions) }

func (d *decisionsProtocol) PromptText(i int) string {
	return d.input + "\n" + d.questions[i].prompt + "\nAnswer:"
}

func (d *decisionsProtocol) Validate() error {
	if err := d.sglang.validate("/v1/decisions", d.servedModel); err != nil {
		return err
	}
	if d.version != nil && *d.version != SGLangDecisionPromptVersion {
		return fmt.Errorf("prompt_format_version %d is not served, this server uses version %d",
			*d.version, SGLangDecisionPromptVersion)
	}
	return nil
}

func (d *decisionsProtocol) Unmarshal(req *endpoint.DecisionRequest, data []byte) error {
	d.questions = nil
	d.sglang = sglangDecisionControls{requestModel: "default"}
	d.version = nil
	d.temperature = 1
	d.returnPromptTokenIDs = false

	var wire sglangDecisionsWire
	if err := decision.DecodeStrict(data, &wire); err != nil {
		return err
	}
	// SGLang's request model accepts read_kwargs but rejects any non-empty value.
	if !isNullDecisionValue(wire.ReadKwargs) {
		var kwargs map[string]json.RawMessage
		if json.Unmarshal(wire.ReadKwargs, &kwargs) != nil || len(kwargs) != 0 {
			// SGLang's wire error text is capitalized; keep it verbatim.
			return errors.New("This model does not support read_kwargs") //nolint:staticcheck
		}
	}
	if !validSystemOneText(wire.Input, false, true) {
		return errors.New("input must be nonblank text, an object, or an array")
	}
	if len(wire.Questions) == 0 {
		return errors.New("questions must be a nonempty array")
	}
	if wire.Model != nil && (isNullDecisionValue(wire.Model) ||
		json.Unmarshal(wire.Model, &d.sglang.requestModel) != nil) {
		return errors.New("model must be a string")
	}
	d.version = wire.PromptFormatVersion
	if raw := wire.Temperature; raw != nil {
		if isNullDecisionValue(raw) || json.Unmarshal(raw, &d.temperature) != nil ||
			d.temperature <= 0 || math.IsInf(d.temperature, 0) || math.IsNaN(d.temperature) {
			return errors.New("temperature must be a finite number greater than zero")
		}
	}
	if raw := wire.ReturnPromptTokenIDs; raw != nil &&
		(isNullDecisionValue(raw) || json.Unmarshal(raw, &d.returnPromptTokenIDs) != nil) {
		return errors.New("return_prompt_token_ids must be a boolean")
	}
	if err := d.sglang.parse(sglangSystemOneRequest{
		chatOptions: wire.ChatTemplateKwargs, images: wire.Images,
	}); err != nil {
		return errors.New(err.Msg)
	}

	req.Model = req.DefaultModel
	d.servedModel = req.DefaultModel
	d.input = decision.Text(wire.Input)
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
		if err := decision.DecodeStrict(raw, &choice); err != nil {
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
		if err := decision.DecodeStrict(raw, &score); err != nil {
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
		if err := decision.DecodeStrict(raw, &yesNo); err != nil {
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

// ComputeLabelIDs implements endpoint's optional decisionLabelIDsComputer.
func (d *decisionsProtocol) ComputeLabelIDs(tok tokenizer.Tokenizer, prompt string,
	promptIDs []uint32, questionIndex int) ([]uint32, error) {
	if !d.returnPromptTokenIDs {
		return nil, nil
	}
	return sglangDecisionLabelIDs(tok, prompt, promptIDs, d.questions[questionIndex])
}

func sglangDecisionLabelIDs(tok tokenizer.Tokenizer, prompt string, promptIDs []uint32,
	q decisionQuestion) ([]uint32, error) {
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

func sglangDecisionLabelID(tok tokenizer.Tokenizer, prompt string, promptIDs []uint32,
	label string) (uint32, error) {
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
	p := decision.Probabilities(n)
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

func (d *decisionsProtocol) BuildResponse(req *endpoint.DecisionRequest, _ string, usage api.OpenAIDecisionUsage) any {
	answers := make(SGLangDecisionAnswers, 0, len(d.questions))
	for i, q := range d.questions {
		p := sglangDecisionProbabilities(len(q.values), d.temperature)
		answer := SGLangDecisionAnswer{Type: q.kind, LabelMass: 1, Probabilities: make(map[string]float64, len(p))}
		score := 0.0
		for j, val := range q.values {
			answer.Probabilities[val.(string)] = p[j]
			score += float64(j) * p[j]
		}
		switch q.kind {
		case "choice":
			choice := q.values[0].(string)
			answer.Choice = &choice
		case "score":
			answer.Score = &score
		}
		if d.returnPromptTokenIDs {
			answer.PromptTokenIDs, answer.LabelTokenIDs = req.WorkerResult(i)
		}
		answers = append(answers, SGLangDecisionAnswerEntry{ID: q.id, SGLangDecisionAnswer: answer})
	}
	return SGLangDecisionsResponse{
		Object:              "decisions",
		Model:               d.sglang.requestModel,
		PromptFormatVersion: SGLangDecisionPromptVersion,
		Answers:             answers,
		Usage: SGLangDecisionUsage{
			PromptTokens: usage.InputTokens,
			TotalTokens:  usage.InputTokens,
		},
	}
}
