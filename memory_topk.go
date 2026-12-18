package core

// betterMemory orders two scored records: higher score first, then id, so
// equal scores always come out in the same order.
func betterMemory(a, b scoredRec) bool {
	if a.score == b.score {
		return a.rec.ID < b.rec.ID
	}
	return a.score > b.score
}
