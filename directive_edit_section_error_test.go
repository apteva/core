package core

import (
	"strings"
	"testing"
)

const labelledDirective = `# Role

Run the weekly operations.

# Working model

Use assigned processes for operating work.

[operating_cycle_restoration]
Own two reporting SOPs. Alexa and Rosie payouts remain blocked.

[review_source_capabilities]
The reviewed connections are read-only.

# Team map

- Finance: payouts`

// A label inside a section is not a heading. The error lists the real
// sections and says which one holds the label, so the retry need not guess.
func TestEvolveSectionNotFoundNamesRealSections(t *testing.T) {
	for _, mode := range []string{"section_replace_line", "section_remove_line"} {
		_, _, err := applyDirectiveEdit(labelledDirective, map[string]string{
			"edit_mode": mode, "section": "operating_cycle_restoration",
			"match": "payouts remain blocked", "content": "Weekly payouts are allowed for five accounts.",
		})
		if err == nil {
			t.Fatalf("%s: edit against a label was accepted", mode)
		}
		message := err.Error()
		for _, want := range []string{`"Role"`, `"Working model"`, `"Team map"`, `text inside the section "Working model"`, `use section "Working model"`} {
			if !strings.Contains(message, want) {
				t.Fatalf("%s: error lacks %s: %s", mode, want, message)
			}
		}
	}

	// With the section the error named, the same edit goes through unchanged.
	updated, _, err := applyDirectiveEdit(labelledDirective, map[string]string{
		"edit_mode": "section_replace_line", "section": "Working model",
		"match": "payouts remain blocked", "content": "Weekly payouts are allowed for five accounts.",
	})
	if err != nil || !strings.Contains(updated, "Weekly payouts are allowed for five accounts.") || strings.Contains(updated, "remain blocked") {
		t.Fatalf("retry against the named section: err=%v", err)
	}
}

// A name that appears nowhere gets the list and no pointer to a section.
func TestEvolveSectionNotFoundListsSectionsOnly(t *testing.T) {
	_, _, err := applyDirectiveEdit(labelledDirective, map[string]string{
		"edit_mode": "section_rename", "section": "Schedule", "content": "Cadence",
	})
	if err == nil {
		t.Fatal("rename of a missing section was accepted")
	}
	message := err.Error()
	if !strings.Contains(message, `"Role", "Working model", "Team map"`) || strings.Contains(message, "text inside") {
		t.Fatalf("error = %s", message)
	}
	// A very short name does not match stray text.
	if err := directiveSectionNotFound(directiveLines(labelledDirective), "own"); strings.Contains(err.Error(), "text inside") {
		t.Fatalf("short name matched body text: %v", err)
	}
	// Repeated headings are listed once and a long list is cut.
	var many strings.Builder
	for i := 0; i < 40; i++ {
		many.WriteString("# Part " + string(rune('A'+i%26)) + string(rune('a'+i/26)) + "\n\nText.\n\n# Role\n\n")
	}
	message = directiveSectionNotFound(directiveLines(many.String()), "Missing").Error()
	if strings.Count(message, `"Role"`) != 1 || !strings.Contains(message, "more") {
		t.Fatalf("long listing = %s", message)
	}
}

// A directive with no headings has no sections to list.
func TestEvolveSectionNotFoundWithoutHeadings(t *testing.T) {
	err := directiveSectionNotFound(directiveLines("Just answer questions politely."), "Schedule")
	if !strings.Contains(err.Error(), "no Markdown headings") {
		t.Fatalf("error = %v", err)
	}
}

// The retry keeps what the model wrote; it is not asked to make it smaller.
func TestEvolveCorrectionKeepsTheContent(t *testing.T) {
	message := directiveEditCorrectionResult(directiveSectionNotFound(directiveLines(labelledDirective), "Schedule"))
	for _, want := range []string{"keep the same content", "without shortening the rule", "retry once now as a section edit"} {
		if !strings.Contains(strings.ToLower(message), strings.ToLower(want)) {
			t.Fatalf("correction lacks %q: %s", want, message)
		}
	}
	if strings.Contains(message, "smallest") {
		t.Fatalf("correction still asks for a smaller edit: %s", message)
	}
}
