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
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/vllm"
)

func TestSGLangSystemOneAnswersPreserveOrder(t *testing.T) {
	p := &systemOneProtocol{}
	req := endpoint.DecisionRequest{Protocol: p, DefaultModel: "m"}
	if err := req.Unmarshal([]byte(`{"model":"m","state":"test","questions":{
		"z-last-alphabetically":{"type":"noul","instructions":"z"},
		"q\"quoted":{"type":"noul","instructions":"quote"},
		"a-first-alphabetically":{"type":"noul","instructions":"a"}}}`)); err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(p.SGLangSystemOneAnswers())
	if err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	if token, err := dec.Token(); err != nil || token != json.Delim('{') {
		t.Fatalf("expected JSON object, got %v (%v)", token, err)
	}
	for _, want := range []string{"z-last-alphabetically", "q\"quoted", "a-first-alphabetically"} {
		if key, err := dec.Token(); err != nil || key != want {
			t.Fatalf("expected key %q, got %v (%v); answers: %s", want, key, err, raw)
		}
		var value json.RawMessage
		if err := dec.Decode(&value); err != nil {
			t.Fatal(err)
		}
	}
	if dec.More() {
		t.Fatal("unexpected trailing answer")
	}
}

func TestSGLangSystemOneAnswersOmitXLabelMass(t *testing.T) {
	body := []byte(`{"model":"m","state":"test","questions":{
		"choice":{"type":"choice","criteria":{"first":null,"second":"other"}},
		"score":{"type":"score","criteria":[{"label":"low"},"high"]},
		"noul":{"type":"noul","instructions":"Is this a test?"}}}`)
	p := &systemOneProtocol{}
	req := endpoint.DecisionRequest{Protocol: p, DefaultModel: "m"}
	if err := req.Unmarshal(body); err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(p.SGLangSystemOneAnswers())
	if err != nil {
		t.Fatal(err)
	}
	var answers map[string]map[string]json.RawMessage
	if err := json.Unmarshal(raw, &answers); err != nil {
		t.Fatal(err)
	}
	for _, kind := range []string{"choice", "score", "noul"} {
		t.Run(kind, func(t *testing.T) {
			answer, ok := answers[kind]
			if !ok {
				t.Fatalf("missing %s answer", kind)
			}
			if _, present := answer["x_label_mass"]; present {
				t.Fatalf("unexpected x_label_mass in %s answer: %s", kind, raw)
			}
		})
	}
}

func TestSGLangSystemOneConfidenceMatchesVLLM(t *testing.T) {
	p := &systemOneProtocol{}
	req := endpoint.DecisionRequest{Protocol: p, DefaultModel: "m"}
	body := []byte(`{"model":"m","state":"test","questions":{
		"choice":{"type":"choice","criteria":{"first":null,"second":null}},
		"score":{"type":"score","criteria":["low","mid","high"]}}}`)
	if err := req.Unmarshal(body); err != nil {
		t.Fatal(err)
	}
	actual := p.SGLangSystemOneAnswers()
	other := &endpoint.DecisionRequest{Protocol: vllm.NewSystemOneProtocol(), DefaultModel: "m"}
	if err := other.Unmarshal(body); err != nil {
		t.Fatal(err)
	}
	want := other.Protocol.BuildResponse(other, "m", api.OpenAIDecisionUsage{}).(api.SystemOneResponse).Answers
	for i, answer := range actual {
		if answer.Confidence == nil || *answer.Confidence != *want[i].Confidence {
			t.Errorf("%s confidence: got %v, want %v", answer.ID, answer.Confidence, *want[i].Confidence)
		}
	}
}

func TestSGLangSystemOneChoiceLimits(t *testing.T) {
	for _, count := range []int{1, 255, 256} {
		t.Run(strconv.Itoa(count), func(t *testing.T) {
			options := make([]string, count)
			for i := range options {
				options[i] = fmt.Sprintf(`"option-%03d":null`, count-i)
			}
			body := fmt.Appendf(nil, `{"model":"m","state":"x","questions":{"q":{"type":"choice","criteria":{%s}}}}`, strings.Join(options, ","))
			p := &systemOneProtocol{}
			req := endpoint.DecisionRequest{Protocol: p, DefaultModel: "m"}
			err := req.Unmarshal(body)
			if count == 256 {
				var schemaErr *SGLangSystemOneSchemaError
				if !errors.As(err, &schemaErr) || schemaErr.Type != "too_long" {
					t.Fatalf("expected too_long validation detail, got %v", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			answers := p.SGLangSystemOneAnswers()
			if len(answers) != 1 || answers[0].ID != "q" {
				t.Fatalf("expected one answer for q: %+v", answers)
			}
			answer := answers[0].SGLangSystemOneAnswer
			if answer.Choice == nil || *answer.Choice != fmt.Sprintf("option-%03d", count) {
				t.Fatalf("choice did not preserve request order: %+v", answer)
			}
			if len(answer.Probabilities) != count {
				t.Fatalf("expected %d probabilities, got %d", count, len(answer.Probabilities))
			}
			var sum float64
			for _, probability := range answer.Probabilities {
				sum += probability
			}
			if math.Abs(sum-1) > 1e-9 {
				t.Fatalf("probability sum = %v", sum)
			}
		})
	}
}

func TestSGLangSystemOneScoreLimits(t *testing.T) {
	for _, count := range []int{1, 10, 11} {
		t.Run(strconv.Itoa(count), func(t *testing.T) {
			levels := make([]json.RawMessage, count)
			for i := range levels {
				levels[i] = json.RawMessage(`{"level":"description"}`)
			}
			criteria, err := json.Marshal(levels)
			if err != nil {
				t.Fatal(err)
			}
			body := fmt.Appendf(nil, `{"model":"m","state":[],"questions":{"q":{"type":"score","criteria":%s}}}`, criteria)
			p := &systemOneProtocol{}
			req := endpoint.DecisionRequest{Protocol: p, DefaultModel: "m"}
			if err := req.Unmarshal(body); count == 11 {
				var schemaErr *SGLangSystemOneSchemaError
				if !errors.As(err, &schemaErr) || schemaErr.Type != "too_long" {
					t.Fatalf("expected too_long validation detail, got %v", err)
				}
				return
			} else if err != nil {
				t.Fatal(err)
			}
			answers := p.SGLangSystemOneAnswers()
			if len(answers) != 1 || answers[0].ID != "q" {
				t.Fatalf("expected one answer for q: %+v", answers)
			}
			answer := answers[0].SGLangSystemOneAnswer
			wantScore := float64(count-1) / 3
			if answer.Score == nil || math.Abs(*answer.Score-wantScore) > 1e-9 || len(answer.Legend) != count {
				t.Fatalf("expected weighted score %v and %d legend entries, got %+v", wantScore, count, answer)
			}
			if count == 1 && (answer.Confidence == nil || *answer.Confidence != 1) {
				t.Fatalf("one-level score must have confidence 1, got %+v", answer)
			}
		})
	}
}
