import fs from 'node:fs';
import {
  toGole, golePairs, goleCount, fromGole,
  toGolePUA, fromGolePUA
} from '@gole-number-system/gole-core';

// IDs are strings throughout. Decode one glyph at a time because fromGolePUA
// returns a JS Number and a whole 21-digit identifier would exceed safe integer precision.
export function decodePairsAsString(pairs) {
  return pairs.map((pair) => {
    const glyph = toGolePUA(pair);
    const value = fromGolePUA(glyph);
    return String(value).padStart(2, '0');
  }).join('');
}

const vectors = ['0', '7', '123', '0123', '000123', '123456', '987654321012345678901'];
const mode = process.argv[2];
if (mode === 'vectors') {
  const out = vectors.map((value) => ({
    input: value,
    ligature: toGole(value, { minPairs: Math.ceil(value.length / 2) }),
    pairs: golePairs(value),
    count: goleCount(value),
    pua: toGolePUA(value, { minPairs: Math.ceil(value.length / 2) }),
    decoded_pairs: decodePairsAsString(golePairs(value))
  }));
  fs.writeFileSync('data/gole_test_vectors.json', JSON.stringify(out, null, 2));
  console.log('Wrote data/gole_test_vectors.json');
} else if (mode === 'selftest') {
  for (const value of vectors) {
    const pairs = golePairs(value);
    const roundTripPadded = decodePairsAsString(pairs);
    if (roundTripPadded !== toGole(value, { minPairs: Math.ceil(value.length / 2) })) {
      throw new Error(`Pair round-trip mismatch for ${value}: ${roundTripPadded}`);
    }
  }
  console.log(`PASS: ${vectors.length} package-backed vectors`);
} else if (mode === 'decode') {
  const pairs = (process.argv[3] || '').split(',').filter(Boolean);
  console.log(decodePairsAsString(pairs));
} else if (mode === 'glyphs') {
  // Generate a JSON map of class labels to official PUA characters for Pillow.
  const out = Array.from({ length: 100 }, (_, i) => {
    const pair = String(i).padStart(2, '0');
    return { pair, pua: toGolePUA(pair) };
  });
  fs.writeFileSync('data/gole_pua_map.json', JSON.stringify(out, null, 2));
  console.log('Wrote data/gole_pua_map.json');
} else {
  console.error('Usage: node src/node/gole_adapter.js vectors|selftest|decode <comma-separated-pairs>|glyphs');
  process.exit(2);
}
