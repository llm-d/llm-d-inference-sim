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
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
)

// SGLangSystemOneSchemaError is one entry in SGLang's FastAPI validation detail list.
// The simulator reports the first invalid field without echoing its input.
type SGLangSystemOneSchemaError struct {
	Type string `json:"type"`
	Loc  []any  `json:"loc"`
	Msg  string `json:"msg"`
}

func (e *SGLangSystemOneSchemaError) Error() string { return e.Msg }

func systemOneSchemaError(kind, message string, loc ...any) *SGLangSystemOneSchemaError {
	return &SGLangSystemOneSchemaError{Type: kind, Loc: append([]any{"body"}, loc...), Msg: message}
}

// DecisionText is a string, object, or array. Optional descriptions may be null.
func validSystemOneText(raw json.RawMessage, optional, nonblank bool) bool {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return optional
	}
	switch raw[0] {
	case '"':
		var s string
		return json.Unmarshal(raw, &s) == nil && (!nonblank || strings.TrimSpace(s) != "")
	case '{':
		var obj map[string]json.RawMessage
		return json.Unmarshal(raw, &obj) == nil && (!nonblank || len(obj) != 0)
	case '[':
		var arr []json.RawMessage
		return json.Unmarshal(raw, &arr) == nil && (!nonblank || len(arr) != 0)
	default:
		return false
	}
}

func (d *DecisionRequest) parseSGLangSystemOne(data []byte) error {
	d.questions = nil
	d.sglang = sglangDecisionControls{}
	var fields map[string]json.RawMessage
	if len(data) == 0 {
		return systemOneSchemaError("missing", "Field required")
	}
	var syntaxErr *json.SyntaxError
	if err := json.Unmarshal(data, &fields); errors.As(err, &syntaxErr) {
		return systemOneSchemaError("json_invalid", "JSON decode error", int(syntaxErr.Offset)-1)
	} else if err != nil || fields == nil {
		return systemOneSchemaError("model_attributes_type", "Input should be a valid dictionary or object to extract fields from")
	}

	for _, field := range []string{"temperature", "prompt_format_version", "return_prompt_token_ids"} {
		if !isNullDecisionValue(fields[field]) {
			return systemOneSchemaError("value_error", fmt.Sprintf("Value error, %s is not part of this API, use /v1/decisions for it", field), field)
		}
	}

	if fields["model"] == nil {
		return systemOneSchemaError("missing", "Field required", "model")
	}
	var model string
	if isNullDecisionValue(fields["model"]) || json.Unmarshal(fields["model"], &model) != nil {
		return systemOneSchemaError("string_type", "Input should be a valid string", "model")
	}
	// SGLang answers with the served model regardless of the requested name.
	d.Model = d.DefaultModel
	d.sglang.requestModel = model

	if fields["state"] == nil {
		return systemOneSchemaError("missing", "Field required", "state")
	}
	if !validSystemOneText(fields["state"], false, false) {
		return systemOneSchemaError("value_error", "State must be a string, object or array", "state")
	}
	d.input = decisionText(fields["state"])

	if schemaErr := d.sglang.parse(fields); schemaErr != nil {
		return schemaErr
	}

	if fields["questions"] == nil {
		return systemOneSchemaError("missing", "Field required", "questions")
	}
	questions, err := parseDecisionObject(fields["questions"])
	if err != nil {
		return systemOneSchemaError("dict_type", "Questions must be an object", "questions")
	}
	if len(questions) == 0 {
		return systemOneSchemaError("too_short", "Questions must not be empty", "questions")
	}
	d.questions = make([]decisionQuestion, 0, len(questions))
	for _, field := range questions {
		q, err := parseSGLangSystemOneQuestion(field)
		if err != nil {
			return err
		}
		d.questions = append(d.questions, q)
	}
	return nil
}

func parseSGLangSystemOneQuestion(field decisionField) (decisionQuestion, error) {
	q := decisionQuestion{id: field.key, prompt: string(field.value)}
	fail := func(kind, message string, loc ...any) (decisionQuestion, error) {
		path := []any{"questions", field.key}
		if q.kind != "" {
			path = append(path, q.kind)
		}
		return q, systemOneSchemaError(kind, message, append(path, loc...)...)
	}
	questionFields, err := parseDecisionObject(field.value)
	if err != nil {
		return fail("dict_type", "Question must be an object")
	}
	var tag json.RawMessage
	for _, field := range questionFields {
		if field.key == "type" {
			tag = field.value
			break
		}
	}
	if tag == nil {
		return fail("union_tag_not_found", "Unable to extract tag using discriminator 'type'")
	}
	var questionType string
	if json.Unmarshal(tag, &questionType) != nil || (questionType != "choice" && questionType != "score" && questionType != "noul") {
		return fail("union_tag_invalid", "Invalid question type")
	}
	q.kind = questionType

	var instructions, criteria json.RawMessage
	for _, f := range questionFields {
		switch f.key {
		case "type":
		case "instructions":
			instructions = f.value
		case "criteria":
			criteria = f.value
		default:
			return fail("extra_forbidden", "Extra inputs are not permitted", f.key)
		}
	}
	if !validSystemOneText(instructions, true, false) {
		return fail("value_error", "Instructions must be a string, object or array", "instructions")
	}
	if criteria == nil && q.kind != "noul" {
		return fail("missing", "Field required", "criteria")
	}
	switch q.kind {
	case "choice":
		options, err := parseDecisionObject(criteria)
		if err != nil {
			return fail("dict_type", "Choice criteria must be an object", "criteria")
		}
		if len(options) < 1 {
			return fail("too_short", "Choice criteria must contain at least one option", "criteria")
		}
		if len(options) > 255 {
			return fail("too_long", "Choice criteria must contain at most 255 options", "criteria")
		}
		names := make([]string, 0, len(options))
		q.values = make([]any, 0, len(options))
		for _, opt := range options {
			if err := validateSGLangOptionName(opt.key, names); err != nil {
				return fail("value_error", err.Error(), "criteria")
			}
			names = append(names, opt.key)
			if !validSystemOneText(opt.value, true, false) {
				return fail("value_error", "Invalid option description", "criteria", opt.key)
			}
			q.values = append(q.values, opt.key)
		}
	case "score":
		if isNullDecisionValue(criteria) || json.Unmarshal(criteria, &q.legend) != nil {
			return fail("list_type", "Score criteria must be a list", "criteria")
		}
		if len(q.legend) < 1 {
			return fail("too_short", "Score criteria must contain at least one level", "criteria")
		}
		if len(q.legend) > 10 {
			return fail("too_long", "Score criteria must contain at most 10 levels", "criteria")
		}
		q.values = make([]any, 0, len(q.legend))
		for i, level := range q.legend {
			if !validSystemOneText(level, false, true) {
				return fail("value_error", "Score level must be nonblank text, object or array", "criteria", i)
			}
			q.values = append(q.values, strconv.Itoa(i))
		}
	case "noul":
		asksSomething := validSystemOneText(instructions, false, true)
		if !isNullDecisionValue(criteria) {
			descriptions, err := parseDecisionObject(criteria)
			if err != nil {
				return fail("dict_type", "Noul criteria must be an object", "criteria")
			}
			for _, f := range descriptions {
				if f.key != "true" && f.key != "false" {
					return fail("extra_forbidden", "Extra inputs are not permitted", "criteria", f.key)
				}
				if !validSystemOneText(f.value, true, false) {
					return fail("value_error", "Invalid noul description", "criteria", f.key)
				}
				asksSomething = asksSomething || validSystemOneText(f.value, false, true)
			}
		}
		if !asksSomething {
			return fail("value_error", "A noul question needs instructions or a true or false description")
		}
		q.values = []any{"yes", "no"}
	}
	return q, nil
}

type sglangDecisionControls struct {
	requestModel string
	hasImages    bool
	chatOptions  map[string]json.RawMessage
}

func isNullDecisionValue(raw json.RawMessage) bool {
	return len(raw) == 0 || bytes.Equal(raw, []byte("null"))
}

func (controls *sglangDecisionControls) parse(fields map[string]json.RawMessage) *SGLangSystemOneSchemaError {
	if raw, ok := fields["chat_template_kwargs"]; ok {
		if isNullDecisionValue(raw) || json.Unmarshal(raw, &controls.chatOptions) != nil {
			return systemOneSchemaError("dict_type", "Input should be a valid dictionary", "chat_template_kwargs")
		}
	}
	if raw, ok := fields["images"]; ok {
		var images []json.RawMessage
		if isNullDecisionValue(raw) || json.Unmarshal(raw, &images) != nil {
			return systemOneSchemaError("list_type", "Input should be a valid list", "images")
		}
		for i, image := range images {
			if !validSGLangDecisionImage(image) {
				return systemOneSchemaError("value_error", "Image must be a URL or image URL object", "images", i)
			}
		}
		controls.hasImages = len(images) != 0
	}
	return nil
}

func validSGLangDecisionImage(raw json.RawMessage) bool {
	var url *string
	if json.Unmarshal(raw, &url) == nil && url != nil {
		return true
	}
	var image struct {
		URL    *string `json:"url"`
		Detail *string `json:"detail"`
	}
	if json.Unmarshal(raw, &image) != nil || image.URL == nil {
		return false
	}
	if image.Detail == nil {
		return true
	}
	switch *image.Detail {
	case "auto", "default", "low", "high":
		return true
	default:
		return false
	}
}

func (controls *sglangDecisionControls) validate(route, servedModel string) error {
	if controls.requestModel != servedModel {
		if _, adapter, ok := strings.Cut(controls.requestModel, ":"); ok && adapter != "" {
			return fmt.Errorf("model names the LoRA adapter %q, which %s does not support", adapter, route)
		}
	}
	if controls.hasImages {
		return fmt.Errorf("%s images require a model served with multimodal input", route)
	}
	if value, ok := controls.chatOptions["enable_thinking"]; ok && string(value) != "false" {
		return errors.New("thinking must be off for decisions")
	}
	return nil
}

func validateSGLangOptionName(name string, previous []string) error {
	trimmed := strings.TrimSpace(name)
	if trimmed == "" || strings.ContainsFunc(name, func(r rune) bool {
		return unicode.IsControl(r) || unicode.Is(unicode.Zl, r) || unicode.Is(unicode.Zp, r)
	}) {
		return fmt.Errorf("invalid option name %q", name)
	}
	for _, seen := range previous {
		if strings.EqualFold(strings.TrimSpace(seen), trimmed) {
			return fmt.Errorf("option name %q repeats another option", name)
		}
	}
	return nil
}

// SGLangSystemOneAnswers keeps the engine-specific wire shape separate while
// using the same deterministic synthetic probabilities as the vLLM endpoint.
func (d *DecisionRequest) SGLangSystemOneAnswers() map[string]api.SGLangSystemOneAnswer {
	answers := make(map[string]api.SGLangSystemOneAnswer, len(d.questions))
	for _, q := range d.questions {
		p := decisionProbabilities(len(q.values))
		// The synthetic distribution assigns all mass to answer labels.
		answer := api.SGLangSystemOneAnswer{Type: q.kind, XLabelMass: 1}
		if q.kind == "noul" {
			answer.Noul = &p[0]
			answers[q.id] = answer
			continue
		}
		answer.Probabilities = make(map[string]float64, len(p))
		for i, value := range q.values {
			answer.Probabilities[value.(string)] = p[i]
		}
		confidence := 1.0
		if q.kind == "choice" {
			choice := q.values[0].(string)
			answer.Choice = &choice
			if len(p) > 1 {
				confidence = (float64(len(p))*p[0] - 1) / float64(len(p)-1)
			}
		} else {
			score := 0.0
			uniformSpread := 0.0
			answer.Legend = make(map[string]json.RawMessage, len(p))
			for i, prob := range p {
				score += float64(i) * prob
				uniformSpread += math.Abs(float64(i) - float64(len(p)-1)/2)
				answer.Legend[q.values[i].(string)] = q.legend[i]
			}
			answer.Score = &score
			if len(p) > 1 {
				confidence = math.Max(0, 1-score/(uniformSpread/float64(len(p))))
			}
		}
		answer.Confidence = &confidence
		answers[q.id] = answer
	}
	return answers
}
