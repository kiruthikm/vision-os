/**
 * Turns the raw sightings of one identity into a readable movement story: stays, moves between places, and the
 * moves that cannot belong to one person.
 *
 * Why this exists: an identity can be seen hundreds of times a day, on neighbouring cameras of one room, so
 * "every camera change is a transition" produced 197 hops for one staff member in one day, drawn as a hairball.
 * It is also the best way to notice a look-alike problem: one name appearing in two rooms a few seconds apart.
 *
 * Pure and dependency free on purpose (no React, no path aliases) so it can be tested directly with real data.
 */

/** A sighting below this confidence is where look-alike and group-average mix-ups concentrate. Percent, 0-100. */
export const WEAK_CONFIDENCE = 60

/** Moving between two different places faster than this cannot be one person walking. */
export const TOO_FAST_SECONDS = 8

/** Sightings of one place further apart than this are two separate stays, not one long presence. */
export const STAY_BREAK_SECONDS = 600

/** A stay of at most this many sightings and this long, between two stays at the same place, is a blip. */
export const BLIP_MAX_SIGHTINGS = 2
export const BLIP_MAX_SECONDS = 30

export interface Sighting {
  cameraId: string
  /** Milliseconds since the epoch. */
  t: number
  /** Percent, 0-100. */
  confidence: number
}

export interface CameraInfo {
  id: string
  name: string
  zone?: string | null
}

export interface MovementOptions {
  /** Sightings below this confidence (percent) are left out. 0 keeps everything. */
  minConfidence: number
  /** Cameras that look at the same zone count as one place. */
  groupByRoom: boolean
  /** Fold one-off sightings elsewhere that sit between two stays at the same place into that place. */
  hideBlips: boolean
}

export const DEFAULT_OPTIONS: MovementOptions = { minConfidence: 0, groupByRoom: true, hideBlips: true }

export interface Place {
  id: string
  label: string
  cameraIds: string[]
}

export interface Stay {
  index: number
  placeId: string
  /** Cameras that saw the person during this stay. */
  cameraIds: string[]
  start: number
  end: number
  sightings: number
  avgConfidence: number
  minConfidence: number
  maxConfidence: number
  /** Place the person was last seen at before this stay (undefined for the first stay). */
  fromPlaceId?: string
  /** Seconds between the last sighting of the previous stay and the first sighting of this one. */
  gapSeconds?: number
  /** True when the previous stay was at a different place. */
  isMove: boolean
  /** Different place reached in less than TOO_FAST_SECONDS: two people share this identity, or two cameras overlap. */
  tooFast: boolean
  /** Even the best sighting of the stay is below WEAK_CONFIDENCE. */
  weak: boolean
}

export interface MoveEdge {
  from: string
  to: string
  count: number
  tooFast: number
  medianGapSeconds: number
}

export interface MovementStats {
  /** Sightings supplied. */
  sightings: number
  /** Left out by the confidence filter. */
  belowConfidence: number
  /** One-off sightings folded away as blips. */
  blipsHidden: number
  /** Share (0-1) of all supplied sightings under WEAK_CONFIDENCE. */
  weakShare: number
  stays: number
  moves: number
  tooFastMoves: number
  /** Places the person was seen at. */
  places: number
}

export interface Movement {
  places: Place[]
  stays: Stay[]
  edges: MoveEdge[]
  stats: MovementStats
}

/** Place of each camera: its zone when cameras are grouped by room, otherwise the camera itself. */
export function buildPlaces(cameras: CameraInfo[], groupByRoom: boolean): { places: Place[]; placeOf: Map<string, string> } {
  const places = new Map<string, Place>()
  const placeOf = new Map<string, string>()
  for (const camera of cameras) {
    const zone = (camera.zone ?? '').trim()
    const grouped = groupByRoom && zone !== ''
    const id = grouped ? `zone:${zone}` : `cam:${camera.id}`
    const label = grouped ? zone : camera.name || camera.id
    const place = places.get(id)
    if (place) place.cameraIds.push(camera.id)
    else places.set(id, { id, label, cameraIds: [camera.id] })
    placeOf.set(camera.id, id)
  }
  return {
    places: [...places.values()].sort((a, b) => a.label.localeCompare(b.label) || a.id.localeCompare(b.id)),
    placeOf,
  }
}

function median(values: number[]): number {
  if (values.length === 0) return 0
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

interface Run {
  placeId: string
  cameraIds: Set<string>
  start: number
  end: number
  confidences: number[]
}

export function analyseMovement(
  sightings: Sighting[],
  cameras: CameraInfo[],
  options: MovementOptions = DEFAULT_OPTIONS,
): Movement {
  const { places, placeOf } = buildPlaces(cameras, options.groupByRoom)
  // A camera the list does not know (removed since) still gets a place of its own.
  const known = new Map(places.map((place) => [place.id, place]))
  const resolve = (cameraId: string): string => {
    let id = placeOf.get(cameraId)
    if (!id) {
      id = `cam:${cameraId}`
      placeOf.set(cameraId, id)
      const place: Place = { id, label: cameraId, cameraIds: [cameraId] }
      known.set(id, place)
      places.push(place)
    }
    return id
  }

  const valid = sightings.filter((s) => Number.isFinite(s.t))
  const ordered = valid
    .map((s, i) => ({ s, i }))
    .sort((a, b) => a.s.t - b.s.t || a.i - b.i)
    .map((x) => x.s)
  const kept = ordered.filter((s) => s.confidence >= options.minConfidence)

  // 1. Runs of consecutive sightings at one place.
  const runs: Run[] = []
  for (const s of kept) {
    const placeId = resolve(s.cameraId)
    const last = runs[runs.length - 1]
    if (last && last.placeId === placeId && (s.t - last.end) / 1000 <= STAY_BREAK_SECONDS) {
      last.end = s.t
      last.cameraIds.add(s.cameraId)
      last.confidences.push(s.confidence)
    } else {
      runs.push({ placeId, cameraIds: new Set([s.cameraId]), start: s.t, end: s.t, confidences: [s.confidence] })
    }
  }

  // 2. Blips: a short one-off visit elsewhere between two stays at the same place.
  let blipsHidden = 0
  if (options.hideBlips) {
    let changed = true
    while (changed) {
      changed = false
      for (let i = 1; i < runs.length - 1; i++) {
        const before = runs[i - 1]
        const run = runs[i]
        const after = runs[i + 1]
        if (
          before.placeId === after.placeId &&
          run.placeId !== before.placeId &&
          run.confidences.length <= BLIP_MAX_SIGHTINGS &&
          (run.end - run.start) / 1000 <= BLIP_MAX_SECONDS &&
          (after.start - before.end) / 1000 <= STAY_BREAK_SECONDS
        ) {
          blipsHidden += run.confidences.length
          before.end = after.end
          after.cameraIds.forEach((c) => before.cameraIds.add(c))
          before.confidences = before.confidences.concat(after.confidences)
          runs.splice(i, 2)
          changed = true
          break
        }
      }
    }
  }

  // 3. Stays, with how the person got there.
  const stays: Stay[] = runs.map((run, index) => {
    const previous = index > 0 ? runs[index - 1] : undefined
    const gapSeconds = previous ? Math.max(0, (run.start - previous.end) / 1000) : undefined
    const isMove = !!previous && previous.placeId !== run.placeId
    const confidences = run.confidences
    return {
      index,
      placeId: run.placeId,
      cameraIds: [...run.cameraIds].sort(),
      start: run.start,
      end: run.end,
      sightings: confidences.length,
      avgConfidence: confidences.reduce((a, b) => a + b, 0) / confidences.length,
      minConfidence: Math.min(...confidences),
      maxConfidence: Math.max(...confidences),
      fromPlaceId: previous?.placeId,
      gapSeconds,
      isMove,
      tooFast: isMove && (gapSeconds ?? Infinity) < TOO_FAST_SECONDS,
      weak: Math.max(...confidences) < WEAK_CONFIDENCE,
    }
  })

  // 4. Moves between places, aggregated.
  const edgeMap = new Map<string, { from: string; to: string; gaps: number[]; tooFast: number }>()
  for (const stay of stays) {
    if (!stay.isMove || stay.fromPlaceId === undefined) continue
    const key = `${stay.fromPlaceId}>${stay.placeId}`
    const edge = edgeMap.get(key) ?? { from: stay.fromPlaceId, to: stay.placeId, gaps: [], tooFast: 0 }
    edge.gaps.push(stay.gapSeconds ?? 0)
    if (stay.tooFast) edge.tooFast += 1
    edgeMap.set(key, edge)
  }
  const edges: MoveEdge[] = [...edgeMap.values()]
    .map((e) => ({ from: e.from, to: e.to, count: e.gaps.length, tooFast: e.tooFast, medianGapSeconds: median(e.gaps) }))
    .sort((a, b) => b.count - a.count || a.from.localeCompare(b.from) || a.to.localeCompare(b.to))

  const weak = valid.filter((s) => s.confidence < WEAK_CONFIDENCE).length
  const moves = stays.filter((s) => s.isMove)
  return {
    places: [...places].sort((a, b) => a.label.localeCompare(b.label) || a.id.localeCompare(b.id)),
    stays,
    edges,
    stats: {
      sightings: valid.length,
      belowConfidence: ordered.length - kept.length,
      blipsHidden,
      weakShare: valid.length ? weak / valid.length : 0,
      stays: stays.length,
      moves: moves.length,
      tooFastMoves: moves.filter((s) => s.tooFast).length,
      places: new Set(stays.map((s) => s.placeId)).size,
    },
  }
}

/** "8 s", "2 min 15 s", "3 h 05 min". */
export function formatSpan(seconds: number): string {
  const total = Math.max(0, Math.round(seconds))
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60
  if (h > 0) return `${h} h ${String(m).padStart(2, '0')} min`
  if (m > 0) return s ? `${m} min ${s} s` : `${m} min`
  return `${s} s`
}
