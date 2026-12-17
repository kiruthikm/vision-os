// Run with: pnpm test:unit   (node's built-in runner; no extra dependencies)
import test from 'node:test'
import assert from 'node:assert/strict'
import {
  analyseMovement,
  buildPlaces,
  formatSpan,
  BLIP_MAX_SECONDS,
  STAY_BREAK_SECONDS,
  TOO_FAST_SECONDS,
  type CameraInfo,
  type MovementOptions,
  type Sighting,
} from './forensic-movement.ts'

const cameras: CameraInfo[] = [
  { id: 'lab', name: 'Laboratory', zone: 'Research Lab' },
  { id: 'lab-b', name: 'Computer Lab (Side View)', zone: 'Research Lab' },
  { id: 'staff', name: 'Staff Room', zone: 'Office Area' },
  { id: 'cabin', name: 'Manager Cabin', zone: 'Office Area' },
  { id: 'gate', name: 'Gate', zone: '' },
]
const T0 = Date.UTC(2026, 11, 17, 6, 0, 0)
const at = (seconds: number, cameraId: string, confidence = 70): Sighting => ({ cameraId, t: T0 + seconds * 1000, confidence })
const opts = (o: Partial<MovementOptions> = {}): MovementOptions => ({ minConfidence: 0, groupByRoom: false, hideBlips: false, ...o })

test('no sightings gives an empty, well-formed result', () => {
  const m = analyseMovement([], cameras, opts())
  assert.equal(m.stays.length, 0)
  assert.equal(m.edges.length, 0)
  assert.deepEqual(m.stats, { sightings: 0, belowConfidence: 0, blipsHidden: 0, weakShare: 0, stays: 0, moves: 0, tooFastMoves: 0, places: 0 })
})

test('consecutive sightings at one camera are one stay with its confidence summary', () => {
  const m = analyseMovement([at(0, 'lab', 60), at(10, 'lab', 70), at(20, 'lab', 80)], cameras, opts())
  assert.equal(m.stays.length, 1)
  const [stay] = m.stays
  assert.equal(stay.sightings, 3)
  assert.equal(stay.avgConfidence, 70)
  assert.equal(stay.minConfidence, 60)
  assert.equal(stay.maxConfidence, 80)
  assert.equal(stay.isMove, false)
  assert.equal(stay.fromPlaceId, undefined)
})

test('cameras of one zone are one place only when grouping by room is on', () => {
  const path = [at(0, 'lab'), at(30, 'lab-b'), at(60, 'lab')]
  assert.equal(analyseMovement(path, cameras, opts({ groupByRoom: false })).stats.moves, 2)
  const grouped = analyseMovement(path, cameras, opts({ groupByRoom: true }))
  assert.equal(grouped.stats.moves, 0)
  assert.equal(grouped.stays.length, 1)
  assert.deepEqual(grouped.stays[0].cameraIds, ['lab', 'lab-b'])
  const { places } = buildPlaces(cameras, true)
  assert.deepEqual(places.map((p) => p.label), ['Gate', 'Office Area', 'Research Lab'], 'a camera with no zone stays a place of its own, named after the camera')
})

test('a long silence at the same place starts a new stay but is not a move', () => {
  const m = analyseMovement([at(0, 'lab'), at(STAY_BREAK_SECONDS + 1, 'lab')], cameras, opts())
  assert.equal(m.stays.length, 2)
  assert.equal(m.stays[1].isMove, false)
  assert.equal(m.stays[1].gapSeconds, STAY_BREAK_SECONDS + 1)
  assert.equal(m.stats.moves, 0)
  assert.equal(analyseMovement([at(0, 'lab'), at(STAY_BREAK_SECONDS, 'lab')], cameras, opts()).stays.length, 1)
})

test('arriving elsewhere faster than a person can walk is flagged, a normal walk is not', () => {
  const fast = analyseMovement([at(0, 'lab'), at(TOO_FAST_SECONDS - 1, 'staff')], cameras, opts())
  assert.equal(fast.stays[1].tooFast, true)
  assert.equal(fast.stats.tooFastMoves, 1)
  assert.equal(fast.edges[0].tooFast, 1)
  const walk = analyseMovement([at(0, 'lab'), at(TOO_FAST_SECONDS, 'staff')], cameras, opts())
  assert.equal(walk.stays[1].tooFast, false)
  assert.equal(walk.stats.tooFastMoves, 0)
})

test('the gap is measured from the last sighting of the previous stay, not from its start', () => {
  const m = analyseMovement([at(0, 'lab'), at(100, 'lab'), at(110, 'staff')], cameras, opts())
  assert.equal(m.stays[1].gapSeconds, 10)
  assert.equal(m.stays[1].tooFast, false)
})

test('a one-off sighting elsewhere between two stays at the same place is folded away', () => {
  const path = [at(0, 'lab'), at(5, 'lab'), at(10, 'staff'), at(15, 'lab'), at(20, 'lab')]
  const hidden = analyseMovement(path, cameras, opts({ hideBlips: true }))
  assert.equal(hidden.stays.length, 1)
  assert.equal(hidden.stats.moves, 0)
  assert.equal(hidden.stats.blipsHidden, 1)
  assert.equal(hidden.stays[0].sightings, 4, 'the folded sighting is not counted in the stay')
  const shown = analyseMovement(path, cameras, opts({ hideBlips: false }))
  assert.equal(shown.stats.moves, 2)
  assert.equal(shown.stats.blipsHidden, 0)
})

test('only real blips are folded: not longer visits, not visits between different places, not at the ends', () => {
  const longVisit = [at(0, 'lab'), at(10, 'staff'), at(10 + BLIP_MAX_SECONDS + 1, 'staff'), at(100, 'lab')]
  assert.equal(analyseMovement(longVisit, cameras, opts({ hideBlips: true })).stats.moves, 2)
  const threeSightings = [at(0, 'lab'), at(10, 'staff'), at(11, 'staff'), at(12, 'staff'), at(20, 'lab')]
  assert.equal(analyseMovement(threeSightings, cameras, opts({ hideBlips: true })).stats.moves, 2)
  const differentNeighbours = [at(0, 'lab'), at(10, 'staff'), at(20, 'gate')]
  assert.equal(analyseMovement(differentNeighbours, cameras, opts({ hideBlips: true })).stats.moves, 2)
  const atTheEnd = [at(0, 'lab'), at(10, 'staff')]
  assert.equal(analyseMovement(atTheEnd, cameras, opts({ hideBlips: true })).stats.moves, 1)
})

test('blips nested in blips fold completely', () => {
  const path = [at(0, 'lab'), at(2, 'staff'), at(4, 'gate'), at(6, 'staff'), at(8, 'lab')]
  const m = analyseMovement(path, cameras, opts({ hideBlips: true }))
  assert.equal(m.stays.length, 1)
  assert.equal(m.stats.blipsHidden, 3)
})

test('the confidence filter drops weak sightings but the weak share still counts all of them', () => {
  const path = [at(0, 'lab', 50), at(1, 'lab', 55), at(2, 'lab', 65), at(3, 'lab', 90)]
  const m = analyseMovement(path, cameras, opts({ minConfidence: 60 }))
  assert.equal(m.stats.sightings, 4)
  assert.equal(m.stats.belowConfidence, 2)
  assert.equal(m.stats.weakShare, 0.5)
  assert.equal(m.stays[0].sightings, 2)
  assert.equal(m.stays[0].weak, false)
  assert.equal(analyseMovement([at(0, 'lab', 51), at(1, 'lab', 59)], cameras, opts()).stays[0].weak, true)
})

test('moves are aggregated per direction with their median gap', () => {
  const path = [at(0, 'lab'), at(20, 'staff'), at(100, 'lab'), at(130, 'staff'), at(300, 'lab')]
  const m = analyseMovement(path, cameras, opts())
  const toStaff = m.edges.find((e) => e.from === 'cam:lab' && e.to === 'cam:staff')!
  const toLab = m.edges.find((e) => e.from === 'cam:staff' && e.to === 'cam:lab')!
  assert.equal(toStaff.count, 2)
  assert.equal(toStaff.medianGapSeconds, 25) // gaps 20 s and 30 s
  assert.equal(toLab.count, 2)
  assert.equal(m.stats.moves, 4)
})

test('input order does not matter and unusable timestamps are ignored', () => {
  const m = analyseMovement([at(30, 'staff'), at(0, 'lab'), { cameraId: 'lab', t: Number.NaN, confidence: 70 }], cameras, opts())
  assert.equal(m.stats.sightings, 2)
  assert.deepEqual(m.stays.map((s) => s.placeId), ['cam:lab', 'cam:staff'])
})

test('a camera missing from the camera list still gets a place', () => {
  const m = analyseMovement([at(0, 'removed-cam'), at(60, 'lab')], cameras, opts())
  assert.equal(m.stays[0].placeId, 'cam:removed-cam')
  assert.ok(m.places.some((p) => p.id === 'cam:removed-cam' && p.label === 'removed-cam'))
})

test('formatSpan', () => {
  assert.equal(formatSpan(8), '8 s')
  assert.equal(formatSpan(135), '2 min 15 s')
  assert.equal(formatSpan(120), '2 min')
  assert.equal(formatSpan(3 * 3600 + 5 * 60), '3 h 05 min')
  assert.equal(formatSpan(-4), '0 s')
})
