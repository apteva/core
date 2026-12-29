package core

import (
	"context"
	"encoding/json"
	"math"
	"slices"
	"strconv"
	"strings"
)

func mcpArgumentsFromStrings(args map[string]string, inputSchema ...map[string]any) map[string]any {
	var props map[string]any
	if len(inputSchema) > 0 && inputSchema[0] != nil {
		if p, ok := inputSchema[0]["properties"].(map[string]any); ok {
			props = p
		}
	}

	out := make(map[string]any, len(args))
	for k, v := range args {
		if prop, ok := props[k]; ok {
			if parsed, ok := coerceMCPArgBySchema(v, prop); ok {
				out[k] = parsed
				continue
			}
		}
		out[k] = parseLegacyMCPArg(v)
	}
	return out
}

// coerceMCPArgBySchema converts a string argument to the first type its schema
// allows that the text fits.
func coerceMCPArgBySchema(v string, prop any) (any, bool) {
	types := propertyTypes(prop)
	for _, typ := range types {
		switch typ {
		case "boolean":
			if b, ok := parseBoolString(v); ok {
				return b, true
			}
		case "integer":
			n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64)
			if err == nil {
				return n, true
			}
		case "number":
			// ParseFloat reads "NaN" and "Infinity", which JSON cannot carry.
			n, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
			if err == nil && !math.IsNaN(n) && !math.IsInf(n, 0) {
				return n, true
			}
		case "array", "object":
			var parsed any
			if json.Unmarshal([]byte(v), &parsed) != nil {
				continue
			}
			_, isArray := parsed.([]any)
			_, isObject := parsed.(map[string]any)
			if parsed == nil || isArray && typ == "array" || isObject && typ == "object" {
				return parsed, true
			}
		case "string":
			return v, true
		}
	}
	if strings.TrimSpace(v) == "null" && slices.Contains(types, "null") {
		return nil, true
	}
	return nil, false
}

// propertyTypes lists the types a property allows, in schema order. Generated
// schemas often write a nullable or mixed type as anyOf or oneOf branches
// instead of a type list.
func propertyTypes(prop any) []string {
	p, ok := prop.(map[string]any)
	if !ok {
		return nil
	}
	types := schemaTypes(p["type"])
	if len(types) > 0 {
		return types
	}
	for _, key := range []string{"anyOf", "oneOf"} {
		branches, _ := p[key].([]any)
		for _, branch := range branches {
			types = append(types, propertyTypes(branch)...)
		}
	}
	return types
}

func schemaTypes(raw any) []string {
	switch t := raw.(type) {
	case string:
		return []string{t}
	case []any:
		out := make([]string, 0, len(t))
		for _, v := range t {
			if s, ok := v.(string); ok {
				out = append(out, s)
			}
		}
		return out
	case []string:
		return t
	default:
		return nil
	}
}

func parseLegacyMCPArg(v string) any {
	if len(v) > 0 && (v[0] == '[' || v[0] == '{') {
		var parsed any
		if json.Unmarshal([]byte(v), &parsed) == nil {
			return parsed
		}
	}
	return v
}

func parseBoolString(v string) (bool, bool) {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "true", "1", "yes", "y", "on":
		return true, true
	case "false", "0", "no", "n", "off":
		return false, true
	default:
		return false, false
	}
}

type canonicalInput struct{}

// Keep provider-native scalar types when a tool accepts open-ended inputs.
// Schema coercion and server-injected identity fields always take precedence.
func mcpArguments(ctx context.Context, args map[string]string, schema map[string]any) map[string]any {
	result := mcpArgumentsFromStrings(args, schema)
	raw, _ := ctx.Value(canonicalInput{}).([]byte)
	if len(raw) == 0 {
		return result
	}
	var native map[string]any
	if json.Unmarshal(raw, &native) != nil {
		return result
	}
	props, _ := schema["properties"].(map[string]any)
	for k, v := range native {
		original, exists := args[k]
		if !exists || props[k] != nil || strings.HasPrefix(k, "_") {
			continue
		}
		switch x := v.(type) {
		case bool:
			if strconv.FormatBool(x) == original {
				result[k] = x
			}
		case float64:
			if n, err := strconv.ParseFloat(original, 64); err == nil && x == n {
				result[k] = x
			}
		}
	}
	return result
}
