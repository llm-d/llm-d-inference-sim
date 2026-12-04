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
	"strconv"
	"strings"
	"testing"
)

func TestSGLangSystemOneChoiceLimits(t *testing.T) {
	for _, count := range []int{1, 255, 256} {
		t.Run(strconv.Itoa(count), func(t *testing.T) {
			options := make([]string, count)
			for i := range options {
				options[i] = fmt.Sprintf(`"option-%03d":null`, count-i)
			}
			body := fmt.Appendf(nil, `{"model":"m","state":"x","questions":{"q":{"type":"choice","criteria":{%s}}}}`, strings.Join(options, ","))
			req := DecisionRequest{Protocol: SGLangSystemOneProtocol, DefaultModel: "m"}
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
			answer := req.SGLangSystemOneAnswers()["q"]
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
			req := DecisionRequest{Protocol: SGLangSystemOneProtocol, DefaultModel: "m"}
			if err := req.Unmarshal(body); count == 11 {
				var schemaErr *SGLangSystemOneSchemaError
				if !errors.As(err, &schemaErr) || schemaErr.Type != "too_long" {
					t.Fatalf("expected too_long validation detail, got %v", err)
				}
				return
			} else if err != nil {
				t.Fatal(err)
			}
			answer := req.SGLangSystemOneAnswers()["q"]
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
