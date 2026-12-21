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

package vllm

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"

	kjson "sigs.k8s.io/json"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/internal/decision"
)

const (
	maxSystemOneQuestions = 64
	maxDecisionQuestions  = 200
)

type decisionQuestion struct {
	id           string
	name         *string
	kind         string
	values       []any
	legend       []json.RawMessage
	prompt       string
	instructions *string
}

type decisionState struct {
	questions           []decisionQuestion
	input               string
	unsupportedControls bool
}

type systemOneProtocol struct {
	decisionState
	systemOne api.SystemOneRequest
}

type decisionsProtocol struct {
	decisionState
	decisions api.DecisionRequest
}

func NewSystemOneProtocol() endpoint.DecisionProtocol { return &systemOneProtocol{} }
func NewDecisionsProtocol() endpoint.DecisionProtocol { return &decisionsProtocol{} }
func (d *decisionState) QuestionCount() int           { return len(d.questions) }
func (d *decisionState) PromptText(i int) string      { return d.input + "\n" + d.questions[i].prompt }

func (d *decisionState) parseControls(data []byte) error {
	var controls struct {
		Stream               bool              `json:"stream"`
		Images               []json.RawMessage `json:"images"`
		Audio                []json.RawMessage `json:"audio"`
		Videos               []json.RawMessage `json:"videos"`
		ReturnPromptTokenIDs bool              `json:"return_prompt_token_ids"`
	}
	if err := kjson.UnmarshalCaseSensitivePreserveInts(data, &controls); err != nil {
		return err
	}
	d.unsupportedControls = controls.Stream || len(controls.Images)+len(controls.Audio)+len(controls.Videos) != 0 || controls.ReturnPromptTokenIDs
	d.questions = nil
	return nil
}

func (d *decisionState) validateControls() error {
	if d.unsupportedControls {
		return errors.New("decision simulation does not support streaming, media inputs, or return_prompt_token_ids")
	}
	return nil
}

func present(v json.RawMessage) json.RawMessage {
	if len(v) == 0 || string(v) == "null" {
		return nil
	}
	return v
}

func setDecisionModel(d *endpoint.DecisionRequest, model *string) {
	if model == nil || *model == "" {
		d.Model = d.DefaultModel
	} else {
		d.Model = *model
	}
}

func (d *systemOneProtocol) Unmarshal(req *endpoint.DecisionRequest, data []byte) error {
	if err := d.parseControls(data); err != nil {
		return err
	}
	var wire api.SystemOneRequest
	if err := kjson.UnmarshalCaseSensitivePreserveInts(data, &wire); err != nil {
		return err
	}
	d.systemOne = wire
	setDecisionModel(req, wire.Model)
	req.CacheSalt = wire.CacheSalt
	d.input = decision.Text(wire.State)
	if wire.Instructions != nil {
		d.input = *wire.Instructions + "\n" + d.input
	}
	if present(wire.Questions) == nil {
		return nil
	}
	fields, err := decision.ParseObject(wire.Questions)
	if err != nil {
		return fmt.Errorf("questions: %w", err)
	}
	for _, field := range fields {
		var spec api.SystemOneQuestion
		if err := decision.DecodeStrict(field.Value, &spec); err != nil {
			return fmt.Errorf("question %q: %w", field.Key, err)
		}
		q := decisionQuestion{id: field.Key, kind: spec.Type, prompt: string(field.Value)}
		switch spec.Type {
		case "choice":
			var options []decision.Field
			if present(spec.Criteria) != nil {
				options, err = decision.ParseObject(spec.Criteria)
				if err != nil {
					return fmt.Errorf("choice criteria: %w", err)
				}
			}
			for _, option := range options {
				q.values = append(q.values, option.Key)
			}
		case "score":
			if spec.Criteria != nil {
				if err := json.Unmarshal(spec.Criteria, &q.legend); err != nil {
					return errors.New("score criteria must be an ordered list of levels")
				}
			}
			for i, level := range q.legend {
				label, err := decisionPythonString(level)
				if err != nil {
					return err
				}
				q.legend[i], err = json.Marshal(label)
				if err != nil {
					return err
				}
				q.values = append(q.values, strconv.Itoa(i))
			}
		case "noul":
			criteria := []decision.Field{}
			if len(spec.Criteria) > 0 && string(spec.Criteria) != "null" {
				var err error
				criteria, err = decision.ParseObject(spec.Criteria)
				if err != nil {
					return errors.New("noul criteria must be an object")
				}
			}
			for _, field := range criteria {
				if field.Key != "true" && field.Key != "false" {
					return errors.New("noul criteria keys must be 'true' or 'false'")
				}
			}
			q.values = []any{"yes", "no"}
		default:
			return fmt.Errorf("unknown question type %q", spec.Type)
		}
		d.questions = append(d.questions, q)
	}
	return nil
}

func (d *decisionsProtocol) Unmarshal(req *endpoint.DecisionRequest, data []byte) error {
	if err := d.parseControls(data); err != nil {
		return err
	}
	var wire api.DecisionRequest
	if err := decision.DecodeStrict(data, &wire); err != nil {
		return err
	}
	d.decisions = wire
	setDecisionModel(req, wire.Model)
	req.CacheSalt = wire.CacheSalt
	var err error
	d.input, err = parseDecisionInput(wire.Input)
	if err != nil {
		return err
	}
	for _, raw := range wire.Questions {
		q, err := parseDecisionQuestion(raw)
		if err != nil {
			return err
		}
		d.questions = append(d.questions, q)
	}
	return nil
}

func parseDecisionQuestion(raw json.RawMessage) (decisionQuestion, error) {
	var spec api.DecisionQuestion
	if err := decision.DecodeStrict(raw, &spec); err != nil {
		return decisionQuestion{}, err
	}
	q := decisionQuestion{kind: spec.Type, prompt: string(raw), instructions: spec.Instructions}
	if len(spec.Name) != 0 {
		if string(spec.Name) == "null" || json.Unmarshal(spec.Name, &q.name) != nil {
			return q, errors.New("name must be a string when provided")
		}
	}
	switch spec.Type {
	case "predicate":
		if spec.Choices != nil || spec.Levels != nil {
			return q, errors.New("predicate questions do not accept choices or levels")
		}
		q.values = []any{false, true}
	case "choice":
		var choices []api.DecisionChoiceOption
		if spec.Choices != nil {
			if err := decision.DecodeStrict(spec.Choices, &choices); err != nil {
				return q, err
			}
		}
		if spec.Levels != nil {
			return q, errors.New("choice questions do not accept levels")
		}
		for _, option := range choices {
			if err := validateDecisionDescription(option.Description); err != nil {
				return q, err
			}
			var value any
			if err := json.Unmarshal(option.Value, &value); err != nil {
				return q, err
			}
			switch value.(type) {
			case string, bool:
			default:
				return q, errors.New("choice values must be strings or booleans")
			}
			q.values = append(q.values, value)
		}
	case "score":
		var levels []api.DecisionScoreLevel
		if spec.Levels != nil {
			if err := decision.DecodeStrict(spec.Levels, &levels); err != nil {
				return q, err
			}
		}
		if spec.Choices != nil {
			return q, errors.New("score questions do not accept choices")
		}
		for i, level := range levels {
			if err := validateDecisionDescription(level.Description); err != nil {
				return q, err
			}
			label, err := json.Marshal(level.Label)
			if err != nil {
				return q, err
			}
			q.legend = append(q.legend, label)
			q.values = append(q.values, i)
		}
	default:
		return q, fmt.Errorf("unknown question type %q", spec.Type)
	}
	return q, nil
}

func validateDecisionDescription(raw json.RawMessage) error {
	if raw == nil {
		return nil
	}
	var text *string
	if json.Unmarshal(raw, &text) != nil || text == nil {
		return errors.New("description must be a string")
	}
	return nil
}

func parseDecisionInput(raw json.RawMessage) (string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil
	}
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return text, nil
	}
	var messages []struct {
		Type    json.RawMessage `json:"type"`
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}
	if err := decision.DecodeStrict(raw, &messages); err != nil {
		return "", errors.New("input must be text or user messages")
	}
	var parts []string
	for _, message := range messages {
		messageType := "message"
		if message.Type != nil && (present(message.Type) == nil || json.Unmarshal(message.Type, &messageType) != nil) {
			return "", errors.New("message type must be message")
		}
		if message.Role != api.RoleUser || messageType != "message" {
			return "", errors.New("input messages must have role user and type message")
		}
		if len(message.Content) == 0 || string(message.Content) == "null" {
			return "", errors.New("message content is required")
		}
		if json.Unmarshal(message.Content, &text) == nil {
			parts = append(parts, text)
			continue
		}
		var content []struct {
			Type string  `json:"type"`
			Text *string `json:"text"`
		}
		if err := decision.DecodeStrict(message.Content, &content); err != nil {
			return "", errors.New("content must be text or input_text parts")
		}
		for _, part := range content {
			if part.Type != api.ResponsesInputText || part.Text == nil {
				return "", errors.New("only input_text content is supported")
			}
			parts = append(parts, *part.Text)
		}
	}
	return strings.Join(parts, "\n"), nil
}

func (d *systemOneProtocol) Validate() error {
	if err := d.validateControls(); err != nil {
		return err
	}
	if present(d.systemOne.State) == nil {
		return errors.New("state is required")
	}
	if err := validateDecisionChatOptions(d.systemOne.ChatTemplateKwargs); err != nil {
		return err
	}
	if len(d.questions) == 0 || len(d.questions) > maxSystemOneQuestions {
		return fmt.Errorf("questions must contain 1 to %d entries", maxSystemOneQuestions)
	}
	for _, q := range d.questions {
		if q.id == "" {
			return errors.New("question ids must not be empty")
		}
		switch q.kind {
		case "choice":
			if len(q.values) == 0 {
				return errors.New("choice criteria must not be empty")
			}
		case "score":
			if len(q.legend) == 0 {
				return errors.New("score criteria must not be empty")
			}
			seen := map[string]bool{}
			for _, level := range q.legend {
				label := string(level)
				if seen[label] {
					return errors.New("score level names must be distinct")
				}
				seen[label] = true
			}
		}
	}
	return nil
}

func (d *decisionsProtocol) Validate() error {
	if err := d.validateControls(); err != nil {
		return err
	}
	if d.decisions.Model == nil {
		return errors.New("model is required")
	}
	if present(d.decisions.Input) == nil {
		return errors.New("input is required")
	}
	if len(d.questions) < 1 || len(d.questions) > maxDecisionQuestions {
		return fmt.Errorf("questions must contain 1 to %d entries", maxDecisionQuestions)
	}
	for _, q := range d.questions {
		if err := validateDecisionQuestion(q); err != nil {
			return err
		}
	}
	return nil
}

func validateDecisionQuestion(q decisionQuestion) error {
	if q.instructions == nil {
		return errors.New("instructions is required")
	}
	switch q.kind {
	case "choice":
		if len(q.values) == 0 {
			return errors.New("choices must not be empty")
		}
		seen := map[any]bool{}
		for _, value := range q.values {
			if seen[value] {
				return errors.New("choice values must be distinct")
			}
			seen[value] = true
		}
	case "score":
		if len(q.legend) == 0 {
			return errors.New("score levels must not be empty")
		}
		for _, level := range q.legend {
			if string(level) == "null" {
				return errors.New("score level label is required")
			}
		}
	}
	return nil
}

func validateDecisionChatOptions(options map[string]json.RawMessage) error {
	if value := options["enable_thinking"]; value != nil && string(value) != "null" && string(value) != "false" {
		return errors.New("thinking must be off for decisions")
	}
	return nil
}

// vLLM System One exposes Python str(level), including repr() of nested values.
func decisionPythonString(raw json.RawMessage) (string, error) {
	var text *string
	if json.Unmarshal(raw, &text) == nil && text != nil {
		return *text, nil
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	value, err := decisionPythonRepr(decoder)
	if err != nil {
		return "", err
	}
	var result strings.Builder
	result.Grow(len(raw))
	value.writeTo(&result)
	return result.String(), nil
}

// Keep nested values separate until duplicate keys are resolved, then write once.
type decisionPythonValue struct {
	text  string
	parts []decisionPythonValue
	end   string
}

func (v decisionPythonValue) writeTo(result *strings.Builder) {
	result.WriteString(v.text)
	for i, part := range v.parts {
		if i > 0 {
			result.WriteString(", ")
		}
		part.writeTo(result)
	}
	result.WriteString(v.end)
}

func decisionPythonRepr(decoder *json.Decoder) (decisionPythonValue, error) {
	token, err := decoder.Token()
	if err != nil {
		return decisionPythonValue{}, err
	}
	switch value := token.(type) {
	case nil:
		return decisionPythonValue{text: "None"}, nil
	case bool:
		if value {
			return decisionPythonValue{text: "True"}, nil
		}
		return decisionPythonValue{text: "False"}, nil
	case string:
		return decisionPythonValue{text: decisionPythonQuote(value)}, nil
	case json.Number:
		text := value.String()
		if !strings.ContainsAny(text, ".eE") {
			if text == "-0" {
				text = "0"
			}
			return decisionPythonValue{text: text}, nil
		}
		number, err := value.Float64()
		if err != nil && !errors.Is(err, strconv.ErrRange) {
			return decisionPythonValue{}, err
		}
		if math.IsInf(number, 0) {
			if number < 0 {
				return decisionPythonValue{text: "-inf"}, nil
			}
			return decisionPythonValue{text: "inf"}, nil
		}
		format := byte('f')
		if number != 0 && (math.Abs(number) < 1e-4 || math.Abs(number) >= 1e16) {
			format = 'e'
		}
		text = strconv.FormatFloat(number, format, -1, 64)
		if !strings.ContainsAny(text, ".e") {
			text += ".0"
		}
		return decisionPythonValue{text: text}, nil
	case json.Delim:
		var parts []decisionPythonValue
		keys := map[string]int{}
		for decoder.More() {
			key := ""
			if value == '{' {
				token, err := decoder.Token()
				if err != nil {
					return decisionPythonValue{}, err
				}
				key = token.(string)
			}
			part, err := decisionPythonRepr(decoder)
			if err != nil {
				return decisionPythonValue{}, err
			}
			if value == '{' {
				part.text = decisionPythonQuote(key) + ": " + part.text
				if index, ok := keys[key]; ok {
					parts[index] = part
					continue
				}
				keys[key] = len(parts)
			}
			parts = append(parts, part)
		}
		if _, err := decoder.Token(); err != nil {
			return decisionPythonValue{}, err
		}
		if value == '{' {
			return decisionPythonValue{text: "{", parts: parts, end: "}"}, nil
		}
		return decisionPythonValue{text: "[", parts: parts, end: "]"}, nil
	default:
		return decisionPythonValue{}, errors.New("invalid score level")
	}
}

func decisionPythonQuote(text string) string {
	quote := '\''
	if strings.ContainsRune(text, '\'') && !strings.ContainsRune(text, '"') {
		quote = '"'
	}
	var result strings.Builder
	result.WriteRune(quote)
	for _, r := range text {
		switch {
		case r == quote || r == '\\':
			result.WriteByte('\\')
			result.WriteRune(r)
		case r == '\n':
			result.WriteString(`\n`)
		case r == '\r':
			result.WriteString(`\r`)
		case r == '\t':
			result.WriteString(`\t`)
		case unicode.IsPrint(r):
			result.WriteRune(r)
		case r <= 0xff:
			fmt.Fprintf(&result, `\x%02x`, r)
		case r <= 0xffff:
			fmt.Fprintf(&result, `\u%04x`, r)
		default:
			fmt.Fprintf(&result, `\U%08x`, r)
		}
	}
	result.WriteRune(quote)
	return result.String()
}

func (d *systemOneProtocol) SystemOneAnswers() (api.SystemOneAnswers, map[string]api.DecisionDiagnostics) {
	answers := make(api.SystemOneAnswers, 0, len(d.questions))
	diagnostics := make(map[string]api.DecisionDiagnostics, len(d.questions))
	for _, q := range d.questions {
		probabilities := decision.Probabilities(len(q.values))
		answers = append(answers, api.SystemOneAnswerEntry{ID: q.id, SystemOneAnswer: systemOneAnswer(q, probabilities, 1)})
		diagnostics[q.id] = api.DecisionDiagnostics{LabelMass: 1, ArgmaxIsLabel: true}
	}
	return answers, diagnostics
}

func (d *decisionsProtocol) DecisionAnswers() []api.DecisionAnswer {
	answers := make([]api.DecisionAnswer, 0, len(d.questions))
	for _, q := range d.questions {
		probabilities := decision.Probabilities(len(q.values))
		answers = append(answers, decisionAnswer(q, probabilities, 1))
	}
	return answers
}

func systemOneAnswer(q decisionQuestion, probabilities []float64, labelMass float64) api.SystemOneAnswer {
	top, confidence := decision.Confidence(probabilities, labelMass)
	answer := api.SystemOneAnswer{
		Type: q.kind, Confidence: &confidence,
		Probabilities: make(map[string]float64, len(q.values)),
	}
	score := 0.0
	for i, value := range q.values {
		answer.Probabilities[value.(string)] = probabilities[i]
		score += float64(i) * probabilities[i]
	}
	switch q.kind {
	case "choice":
		value := q.values[top].(string)
		answer.Choice = &value
	case "score":
		answer.Score = &score
		if len(q.legend) > 0 {
			answer.Legend = make(map[string]string, len(q.legend))
			for i, level := range q.legend {
				answer.Legend[strconv.Itoa(i)] = decision.Text(level)
			}
		}
	case "noul":
		answer.Noul = &probabilities[0]
	}
	return answer
}

func decisionAnswer(q decisionQuestion, probabilities []float64, labelMass float64) api.DecisionAnswer {
	answer := api.DecisionAnswer{Type: q.kind, Name: q.name}
	if q.kind == "predicate" {
		answer.Probability = &probabilities[1]
	} else {
		top := slices.Index(probabilities, slices.Max(probabilities))
		confidence := probabilities[top] * labelMass
		answer.Confidence = &confidence
		answer.Probabilities = make([]api.DecisionProbability, len(q.values))
		score := 0.0
		for i, value := range q.values {
			p := api.DecisionProbability{Value: value, Probability: probabilities[i]}
			if q.kind == "score" {
				label := decision.Text(q.legend[i])
				p.Label = &label
				score += float64(i) * probabilities[i]
			}
			answer.Probabilities[i] = p
		}
		if q.kind == "score" {
			answer.Score = &score
		} else {
			answer.Choice = q.values[top]
		}
	}
	return answer
}

func (d *systemOneProtocol) BuildResponse(req *endpoint.DecisionRequest, model string, usage api.OpenAIDecisionUsage) any {
	answers, diagnostics := d.SystemOneAnswers()
	return api.SystemOneResponse{
		ID:          "decision-" + req.GetRequestID(),
		Object:      "structured_decision",
		Created:     time.Now().Unix(),
		Model:       model,
		Answers:     answers,
		Diagnostics: diagnostics,
		Usage:       usage.DecisionUsage,
	}
}

func (d *decisionsProtocol) BuildResponse(_ *endpoint.DecisionRequest, model string, usage api.OpenAIDecisionUsage) any {
	return api.DecisionsResponse{Model: model, Answers: d.DecisionAnswers(), Usage: usage}
}
