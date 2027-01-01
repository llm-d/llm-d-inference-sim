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

package endpoint

import (
	"encoding/json"
	"math"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("createArgument with under-specified schemas", func() {
	var (
		config *common.ToolCallConfig
		random *common.Random
	)

	BeforeEach(func() {
		config = &common.ToolCallConfig{
			MinToolCallArrayParamLength:               1,
			MaxToolCallArrayParamLength:               5,
			MinToolCallIntegerParam:                   0,
			MaxToolCallIntegerParam:                   10,
			MinToolCallNumberParam:                    0,
			MaxToolCallNumberParam:                    10,
			ObjectToolCallNotRequiredParamProbability: 100,
		}
		random = common.NewRandom(0, 0)
	})

	// property unmarshals a JSON schema fragment the way production code receives it.
	property := func(schemaJSON string) any {
		var value any
		Expect(json.Unmarshal([]byte(schemaJSON), &value)).To(Succeed())
		return value
	}

	It("generates an empty array when an array property omits items", func() {
		arg, err := createArgument(property(`{"type": "array"}`), config, random)

		Expect(err).NotTo(HaveOccurred())
		Expect(arg).To(BeAssignableToTypeOf([]any{}))
		Expect(arg).To(BeEmpty())
	})

	It("generates an empty object when an object property omits properties", func() {
		arg, err := createArgument(property(`{"type": "object"}`), config, random)

		Expect(err).NotTo(HaveOccurred())
		Expect(arg).To(BeAssignableToTypeOf(map[string]any{}))
		Expect(arg).To(BeEmpty())
	})

	// A bound the schema leaves out falls back to the configured one (1 and 5
	// here), which can contradict the bound the schema does set.
	DescribeTable("generates an array within the bound the schema sets when it is outside the configured range",
		func(schemaJSON string, expectedLen int) {
			arg, err := createArgument(property(schemaJSON), config, random)

			Expect(err).NotTo(HaveOccurred())
			Expect(arg).To(HaveLen(expectedLen))
		},
		Entry("minItems above the configured maximum",
			`{"type": "array", "items": {"type": "string"}, "minItems": 7}`, 7),
		Entry("maxItems below the configured minimum",
			`{"type": "array", "items": {"type": "string"}, "maxItems": 0}`, 0),
	)

	It("rejects an array whose own minItems is greater than its maxItems", func() {
		_, err := createArgument(
			property(`{"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 1}`),
			config, random)

		Expect(err).To(MatchError(ContainSubstring("minItems (3) is greater than maxItems(1)")))
	})

	DescribeTable("rejects an array with a negative bound",
		func(schemaJSON string) {
			_, err := createArgument(property(schemaJSON), config, random)

			Expect(err).To(MatchError(ContainSubstring("must not be negative")))
		},
		Entry("minItems", `{"type": "array", "items": {"type": "string"}, "minItems": -1}`),
		Entry("maxItems", `{"type": "array", "items": {"type": "string"}, "maxItems": -1}`),
	)

	// low and high are inclusive. The configured range is 0 to 10 for both types.
	DescribeTable("generates a number within the bounds the schema sets",
		func(schemaJSON string, low, high any) {
			for range 100 {
				arg, err := createArgument(property(schemaJSON), config, random)

				Expect(err).NotTo(HaveOccurred())
				Expect(arg).To(And(BeNumerically(">=", low), BeNumerically("<=", high)))
			}
		},
		Entry("integer with both bounds", `{"type": "integer", "minimum": 20, "maximum": 21}`, 20.0, 21.0),
		Entry("integer with minimum equal to maximum", `{"type": "integer", "minimum": 20, "maximum": 20}`, 20.0, 20.0),
		Entry("integer with a negative range", `{"type": "integer", "minimum": -21, "maximum": -20}`, -21.0, -20.0),
		Entry("integer with minimum inside the configured range", `{"type": "integer", "minimum": 9}`, 9.0, 10.0),
		Entry("integer with maximum inside the configured range", `{"type": "integer", "maximum": 1}`, 0.0, 1.0),
		Entry("integer with minimum above the configured maximum", `{"type": "integer", "minimum": 20}`, 20.0, 20.0),
		Entry("integer with maximum below the configured minimum", `{"type": "integer", "maximum": -20}`, -20.0, -20.0),
		Entry("integer with exclusive minimum above the configured maximum",
			`{"type": "integer", "exclusiveMinimum": 20}`, 21.0, 21.0),
		Entry("integer with exclusive maximum below the configured minimum",
			`{"type": "integer", "exclusiveMaximum": -20}`, -21.0, -21.0),
		Entry("integer with fractional bounds", `{"type": "integer", "minimum": 19.5, "maximum": 21.5}`, 20.0, 21.0),
		Entry("integer with exclusive bounds",
			`{"type": "integer", "exclusiveMinimum": 19, "exclusiveMaximum": 21}`, 20.0, 20.0),
		Entry("integer with fractional exclusive bounds",
			`{"type": "integer", "exclusiveMinimum": 19.5, "exclusiveMaximum": 20.5}`, 20.0, 20.0),
		Entry("integer with boolean exclusive bounds",
			`{"type": "integer", "minimum": 19, "exclusiveMinimum": true, "maximum": 21, "exclusiveMaximum": true}`, 20.0, 20.0),
		Entry("integer with exclusive bounds set to false",
			`{"type": "integer", "minimum": 20, "exclusiveMinimum": false, "maximum": 20, "exclusiveMaximum": false}`, 20.0, 20.0),
		Entry("integer with exclusive bounds equal to the inclusive ones",
			`{"type": "integer", "minimum": 19, "exclusiveMinimum": 19, "maximum": 21, "exclusiveMaximum": 21}`, 20.0, 20.0),
		Entry("integer with exclusive bounds looser than the inclusive ones",
			`{"type": "integer", "minimum": 20, "exclusiveMinimum": 15, "maximum": 20, "exclusiveMaximum": 25}`, 20.0, 20.0),
		Entry("integer with the whole int64 range",
			`{"type": "integer", "minimum": -9223372036854775808, "maximum": 9223372036854775807}`,
			float64(math.MinInt64), float64(math.MaxInt64)),
		Entry("integer with the lowest int64 as maximum",
			`{"type": "integer", "maximum": -9223372036854775808}`, math.MinInt64, math.MinInt64),
		Entry("integer with minimum below int64 and the lowest int64 as maximum",
			`{"type": "integer", "minimum": -1e300, "maximum": -9223372036854775808}`, math.MinInt64, math.MinInt64),
		Entry("integer with the largest int64 as maximum",
			`{"type": "integer", "minimum": 20, "maximum": 9223372036854775807}`, 20.0, float64(math.MaxInt64)),
		Entry("integer from 0 to the largest int64",
			`{"type": "integer", "minimum": 0, "maximum": 9223372036854775807}`, 0, float64(math.MaxInt64)),
		Entry("integer with bounds wider than int64",
			`{"type": "integer", "minimum": -1e300, "maximum": 1e300}`, float64(math.MinInt64), float64(math.MaxInt64)),
		// 2^53 is the first integer whose successor is not a float64.
		Entry("integer with exclusive bounds two apart at 2^53",
			`{"type": "integer", "exclusiveMinimum": 9007199254740992, "exclusiveMaximum": 9007199254740994}`,
			9007199254740993, 9007199254740993),
		Entry("number with both bounds", `{"type": "number", "minimum": 20.5, "maximum": 20.6}`, 20.5, 20.6),
		Entry("number with minimum equal to maximum", `{"type": "number", "minimum": 20.5, "maximum": 20.5}`, 20.5, 20.5),
		Entry("number with a negative range", `{"type": "number", "minimum": -20.6, "maximum": -20.5}`, -20.6, -20.5),
		Entry("number with minimum above the configured maximum", `{"type": "number", "minimum": 20.5}`, 20.5, 20.5),
		Entry("number with maximum below the configured minimum", `{"type": "number", "maximum": -20.5}`, -20.5, -20.5),
		Entry("number with exclusive minimum above the configured maximum",
			`{"type": "number", "exclusiveMinimum": 20.5}`, math.Nextafter(20.5, 21), math.Nextafter(20.5, 21)),
		Entry("number with exclusive maximum below the configured minimum",
			`{"type": "number", "exclusiveMaximum": -20.5}`, math.Nextafter(-20.5, -21), math.Nextafter(-20.5, -21)),
		// One float64 lies strictly between these bounds.
		Entry("number with exclusive bounds",
			`{"type": "number", "exclusiveMinimum": 32, "exclusiveMaximum": 32.000000000000014}`,
			32.00000000000001, 32.00000000000001),
		Entry("number with boolean exclusive bounds",
			`{"type": "number", "minimum": 32, "exclusiveMinimum": true, "maximum": 32.000000000000014, "exclusiveMaximum": true}`,
			32.00000000000001, 32.00000000000001),
		Entry("number with the whole float64 range",
			`{"type": "number", "minimum": -1.7976931348623157e308, "maximum": 1.7976931348623157e308}`,
			-math.MaxFloat64, math.MaxFloat64),
		Entry("number with a range just wider than the largest float64",
			`{"type": "number", "minimum": -2.9937604643020797e292, "maximum": 1.7976931348623157e308}`,
			-2.9937604643020797e292, math.MaxFloat64),
		Entry("nullable integer", `{"type": ["null", "integer"], "minimum": 20, "maximum": 21}`, 20.0, 21.0),
		Entry("enum with bounds that no number satisfies",
			`{"type": "integer", "enum": [20], "minimum": 3, "maximum": 1}`, 20.0, 20.0),
	)

	DescribeTable("rejects bounds that no number satisfies",
		func(schemaJSON string) {
			_, err := createArgument(property(schemaJSON), config, random)

			Expect(err).To(MatchError(ContainSubstring("within the schema's bounds")))
		},
		Entry("integer minimum above maximum", `{"type": "integer", "minimum": 3, "maximum": 1}`),
		Entry("no integer between the bounds", `{"type": "integer", "minimum": 1.2, "maximum": 1.8}`),
		Entry("integer exclusive bounds that are equal",
			`{"type": "integer", "exclusiveMinimum": 3, "exclusiveMaximum": 3}`),
		Entry("integer minimum above int64", `{"type": "integer", "minimum": 1e300}`),
		Entry("integer maximum below int64", `{"type": "integer", "maximum": -1e300}`),
		Entry("integer below the lowest int64", `{"type": "integer", "exclusiveMaximum": -9223372036854775808}`),
		Entry("integer above and at the lowest int64",
			`{"type": "integer", "exclusiveMinimum": -9223372036854775808, "maximum": -9223372036854775808}`),
		Entry("number above the largest float64", `{"type": "number", "exclusiveMinimum": 1.7976931348623157e308}`),
		Entry("number below the lowest float64", `{"type": "number", "exclusiveMaximum": -1.7976931348623157e308}`),
		Entry("number minimum above maximum", `{"type": "number", "minimum": 3.5, "maximum": 1.5}`),
		Entry("number exclusive bounds that are equal",
			`{"type": "number", "exclusiveMinimum": 3.5, "exclusiveMaximum": 3.5}`),
	)

	It("draws every integer within the bounds", func() {
		drawn := map[any]bool{}
		for range 100 {
			arg, err := createArgument(property(`{"type": "integer", "minimum": 20, "maximum": 21}`), config, random)
			Expect(err).NotTo(HaveOccurred())
			drawn[arg] = true
		}

		Expect(drawn).To(Equal(map[any]bool{20: true, 21: true}))
	})

	It("keeps a large configured integer exact when the schema sets no bounds", func() {
		const configured = 9007199254740993 // 2^53 + 1, which float64 cannot hold
		arg, err := createArgument(property(`{"type": "integer"}`), &common.ToolCallConfig{
			MinToolCallIntegerParam: configured, MaxToolCallIntegerParam: configured}, random)

		Expect(err).NotTo(HaveOccurred())
		Expect(arg).To(Equal(configured))
	})

	It("generates an integer when the configured minimum is the lowest int64", func() {
		arg, err := createArgument(property(`{"type": "integer", "maximum": 9223372036854775807}`),
			&common.ToolCallConfig{MinToolCallIntegerParam: math.MinInt64}, random)

		Expect(err).NotTo(HaveOccurred())
		Expect(arg).To(BeAssignableToTypeOf(0))
	})

	// Drawing the value above the maximum is too unlikely to show in a sample, so this checks the range.
	It("keeps the maximum when the range is the negative int64 values", func() {
		low, high, err := integerRange(map[string]any{"minimum": float64(math.MinInt64), "maximum": -1.0}, 0, 10)

		Expect(err).NotTo(HaveOccurred())
		Expect(high).To(Equal(-1))
		Expect(low).To(BeNumerically("<", high))
		Expect(high - low).To(And(BeNumerically(">", 0), BeNumerically("<", math.MaxInt)))
	})

	It("ignores bounds that are not numbers", func() {
		arg, err := createArgument(
			property(`{"type": "integer", "minimum": "20", "maximum": null, "exclusiveMinimum": "20"}`), config, random)

		Expect(err).NotTo(HaveOccurred())
		Expect(arg).To(And(BeNumerically(">=", 0), BeNumerically("<=", 10)))
	})

	It("still generates nested values when properties are present", func() {
		arg, err := createArgument(
			property(`{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}`),
			config, random)

		Expect(err).NotTo(HaveOccurred())
		Expect(arg).To(HaveKey("city"))
	})
})

var _ = Describe("generateToolArguments with a seed", func() {
	It("generates the same arguments for the same seed", func() {
		var tool api.Tool
		Expect(json.Unmarshal([]byte(`{"type": "function", "function": {"name": "get_weather", "parameters": {
			"type": "object",
			"properties": {
				"city": {"type": "string"},
				"country": {"type": "string"},
				"unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
				"days": {"type": "integer"},
				"location": {"type": "object", "properties": {
					"street": {"type": "string"}, "zip": {"type": "string"}, "floor": {"type": "integer"}},
					"required": ["street", "zip", "floor"]}},
			"required": ["city", "country", "unit", "days", "location"]}}}`), &tool)).To(Succeed())
		config := &common.ToolCallConfig{MaxToolCallIntegerParam: 100}

		first, err := generateToolArguments(tool, config, common.NewRandom(100, 0))
		Expect(err).NotTo(HaveOccurred())
		for range 20 {
			args, err := generateToolArguments(tool, config, common.NewRandom(100, 0))
			Expect(err).NotTo(HaveOccurred())
			Expect(args).To(Equal(first))
		}
	})
})
