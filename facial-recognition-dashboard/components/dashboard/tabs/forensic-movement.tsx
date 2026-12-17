'use client'

import { useEffect, useMemo, useRef, useState } from 'react'
import { Activity, AlertTriangle, ArrowRight, History, MonitorPlay } from 'lucide-react'
import { cn } from '@/lib/utils'
import { formatClockMs, formatDayMs, formatTimeMs, parseDateSafe } from '@/lib/format'
import {
  analyseMovement,
  formatSpan,
  TOO_FAST_SECONDS,
  WEAK_CONFIDENCE,
  type Movement,
  type MoveEdge,
  type MovementOptions,
  type Place,
  type Stay,
} from '@/lib/forensic-movement'
import type { TrajectoryNode } from '@/lib/types'

const CONFIDENCE_CHOICES = [
  { value: 0, label: 'All' },
  { value: 50, label: '≥ 50%' },
  { value: 60, label: '≥ 60%' },
  { value: 70, label: '≥ 70%' },
]

interface Props {
  path: TrajectoryNode[]
  cameras: { id: string; name: string; zone?: string | null }[]
  options: MovementOptions
  onOptionsChange: (options: MovementOptions) => void
  subjectName: string
  /** Sightings in the searched window; more than `path.length` when the server sent only the newest ones. */
  totalSightings?: number
}

export function ForensicMovement({ path, cameras, options, onOptionsChange, subjectName, totalSightings }: Props) {
  const sightings = useMemo(
    () => path.map((node) => ({
      cameraId: node.cameraId,
      t: parseDateSafe(node.timestamp)?.getTime() ?? Number.NaN,
      confidence: node.confidence,
    })),
    [path],
  )
  const movement = useMemo(() => analyseMovement(sightings, cameras, options), [sightings, cameras, options])
  const placeById = useMemo(() => new Map(movement.places.map((place) => [place.id, place])), [movement.places])
  const [active, setActive] = useState<number | null>(null)
  useEffect(() => { setActive(null) }, [movement])

  const { stats, stays } = movement
  const activeStay = active !== null ? stays[active] ?? null : null
  const set = (patch: Partial<MovementOptions>) => onOptionsChange({ ...options, ...patch })

  if (path.length === 0) {
    return (
      <div className="flex flex-1 items-center justify-center rounded-lg border border-border/60 bg-card/30 p-10 text-center">
        <div className="max-w-md">
          <p className="text-sm font-medium text-foreground">No sightings of {subjectName} in this window</p>
          <p className="mt-1 text-xs text-muted-foreground">
            The time window, camera and gender filters on the left apply to the path as well. Widen them and search again.
          </p>
        </div>
      </div>
    )
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3">
      {/* Controls and the plain-language summary */}
      <div className="flex shrink-0 flex-col gap-2 rounded-lg border border-border/60 bg-card/30 p-3">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
          <div className="flex items-center gap-1.5" role="group" aria-label="Minimum confidence">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">Sightings</span>
            {CONFIDENCE_CHOICES.map((choice) => (
              <button
                key={choice.value}
                type="button"
                aria-pressed={options.minConfidence === choice.value}
                onClick={() => set({ minConfidence: choice.value })}
                className={cn(
                  'rounded-md border px-2 py-0.5 text-[11px] transition-colors',
                  options.minConfidence === choice.value
                    ? 'border-info/40 bg-info/15 text-info'
                    : 'border-border bg-card/50 text-muted-foreground hover:bg-muted hover:text-foreground',
                )}
              >
                {choice.label}
              </button>
            ))}
          </div>
          <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-muted-foreground" title="Cameras that watch the same zone count as one place">
            <input type="checkbox" className="accent-[var(--color-info)]" checked={options.groupByRoom} onChange={(e) => set({ groupByRoom: e.target.checked })} />
            Group cameras by room
          </label>
          <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-muted-foreground" title="A one or two sighting visit elsewhere between two stays at the same place is folded into that place">
            <input type="checkbox" className="accent-[var(--color-info)]" checked={options.hideBlips} onChange={(e) => set({ hideBlips: e.target.checked })} />
            Fold one-off blips
          </label>
        </div>

        <p className="text-xs text-muted-foreground" data-testid="movement-summary">
          <span className="font-mono text-foreground">{(stats.sightings - stats.belowConfidence).toLocaleString()}</span> sightings
          {' → '}
          <span className="font-mono text-foreground">{stats.stays}</span> stays in{' '}
          <span className="font-mono text-foreground">{stats.places}</span> {stats.places === 1 ? 'place' : 'places'}
          {', '}
          <span className="font-mono text-foreground">{stats.moves}</span> {stats.moves === 1 ? 'move' : 'moves'}
          {stats.belowConfidence > 0 && <> · {stats.belowConfidence.toLocaleString()} under {options.minConfidence}% left out</>}
          {stats.blipsHidden > 0 && <> · {stats.blipsHidden.toLocaleString()} one-off {stats.blipsHidden === 1 ? 'sighting' : 'sightings'} folded</>}
          {totalSightings !== undefined && totalSightings > path.length && (
            <span className="text-warning"> · newest {path.length.toLocaleString()} of {totalSightings.toLocaleString()} sightings in this window</span>
          )}
        </p>

        {stats.tooFastMoves > 0 && (
          <div role="note" className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 p-2.5 text-xs">
            <AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-warning" />
            <p className="text-foreground/90">
              <span className="font-semibold">{stats.tooFastMoves} {stats.tooFastMoves === 1 ? 'move puts' : 'moves put'} {subjectName} in two different places within {TOO_FAST_SECONDS} s.</span>{' '}
              One person cannot do that: the name is probably shared by more than one person, or two cameras overlap. Check those sightings before relying on this path.
              {options.minConfidence < WEAK_CONFIDENCE && stats.weakShare >= 0.3 && (
                <>
                  {' '}{Math.round(stats.weakShare * 100)}% of the sightings are under {WEAK_CONFIDENCE}%.{' '}
                  <button type="button" className="font-medium text-info underline-offset-2 hover:underline" onClick={() => set({ minConfidence: WEAK_CONFIDENCE })}>
                    Leave those out
                  </button>
                </>
              )}
            </p>
          </div>
        )}
      </div>

      <div className="grid min-h-[420px] flex-1 grid-cols-1 gap-4 lg:grid-cols-[1fr_320px]">
        <div className="flex min-w-0 flex-col gap-4">
          <MovementGraph movement={movement} activeStay={activeStay} onSelect={setActive} />
          <StayTimeline stays={stays} placeById={placeById} active={active} onSelect={setActive} />
        </div>
        <StayLog stays={stays} placeById={placeById} active={active} onSelect={setActive} />
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------------------------------------------------- graph */

const W = 800
const H = 520
const CX = W / 2
const CY = H / 2 + 5
const RING = 185

interface Laid extends Place {
  x: number
  y: number
  r: number
  angle: number
  stays: number
}

function edgeTone(edge: MoveEdge): 'normal' | 'warn' | 'bad' {
  if (edge.tooFast === 0) return 'normal'
  return edge.tooFast / edge.count >= 0.3 ? 'bad' : 'warn'
}

const TONE_COLOR = {
  normal: 'var(--color-info)',
  warn: 'var(--color-warning)',
  bad: 'var(--color-destructive)',
} as const

function MovementGraph({ movement, activeStay, onSelect }: { movement: Movement; activeStay: Stay | null; onSelect: (index: number) => void }) {
  const { places, stays, edges } = movement

  const nodes = useMemo<Laid[]>(() => {
    const perPlace = new Map<string, number>()
    for (const stay of stays) perPlace.set(stay.placeId, (perPlace.get(stay.placeId) ?? 0) + 1)
    const most = Math.max(1, ...perPlace.values())
    return places.map((place, i) => {
      const angle = (i / Math.max(1, places.length)) * Math.PI * 2 - Math.PI / 2
      const count = perPlace.get(place.id) ?? 0
      return {
        ...place,
        angle,
        x: CX + RING * Math.cos(angle),
        y: CY + RING * Math.sin(angle),
        r: count === 0 ? 9 : 12 + 14 * Math.sqrt(count / most),
        stays: count,
      }
    })
  }, [places, stays])
  const nodeById = useMemo(() => new Map(nodes.map((n) => [n.id, n])), [nodes])
  const hasEdge = useMemo(() => new Set(edges.map((e) => `${e.from}>${e.to}`)), [edges])
  const firstStayAt = (placeId: string) => stays.find((s) => s.placeId === placeId)?.index

  const activeEdgeKey = activeStay?.isMove && activeStay.fromPlaceId ? `${activeStay.fromPlaceId}>${activeStay.placeId}` : null
  const dim = activeStay !== null

  return (
    <div className="relative flex min-h-[320px] flex-1 flex-col overflow-hidden rounded-lg border border-border/60 bg-card/30">
      <div className="absolute left-4 top-3 z-10 flex items-center gap-3">
        <h3 className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
          <MonitorPlay className="size-3.5" /> Camera Movement Network
        </h3>
      </div>
      <div className="absolute right-4 top-3 z-10 flex items-center gap-3 text-[10px] text-muted-foreground">
        <span className="flex items-center gap-1"><i className="inline-block h-0.5 w-4 rounded bg-info" /> move</span>
        <span className="flex items-center gap-1"><i className="inline-block h-0.5 w-4 rounded bg-warning" /> some too fast</span>
        <span className="flex items-center gap-1"><i className="inline-block h-0.5 w-4 rounded bg-destructive" /> mostly too fast</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="absolute inset-0 h-full w-full" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Movement between places">
        <defs>
          {(['normal', 'warn', 'bad'] as const).map((tone) => (
            <marker key={tone} id={`mv-arrow-${tone}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto">
              <path d="M 0 0 L 10 5 L 0 10 z" fill={TONE_COLOR[tone]} />
            </marker>
          ))}
        </defs>

        {edges.map((edge) => {
          const a = nodeById.get(edge.from)
          const b = nodeById.get(edge.to)
          if (!a || !b) return null
          const dx = b.x - a.x
          const dy = b.y - a.y
          const dist = Math.hypot(dx, dy) || 1
          const ux = dx / dist
          const uy = dy / dist
          // Two directions between the same places bow to opposite sides so both stay visible.
          const bow = hasEdge.has(`${edge.to}>${edge.from}`) ? 20 : 0
          const cx = (a.x + b.x) / 2 - uy * bow * 2
          const cy = (a.y + b.y) / 2 + ux * bow * 2
          const sLen = Math.hypot(cx - a.x, cy - a.y) || 1
          const eLen = Math.hypot(b.x - cx, b.y - cy) || 1
          const sx = a.x + ((cx - a.x) / sLen) * (a.r + 2)
          const sy = a.y + ((cy - a.y) / sLen) * (a.r + 2)
          const ex = b.x - ((b.x - cx) / eLen) * (b.r + 3)
          const ey = b.y - ((b.y - cy) / eLen) * (b.r + 3)
          const tone = edgeTone(edge)
          const key = `${edge.from}>${edge.to}`
          const isActive = activeEdgeKey === key
          const width = Math.min(7, 1.2 + 1.5 * Math.log2(1 + edge.count))
          const mx = 0.25 * sx + 0.5 * cx + 0.25 * ex
          const my = 0.25 * sy + 0.5 * cy + 0.25 * ey
          const opacity = dim ? (isActive ? 1 : 0.18) : 0.75
          const title = `${nodeById.get(edge.from)?.label} → ${nodeById.get(edge.to)?.label}: ${edge.count} ${edge.count === 1 ? 'move' : 'moves'}, typically ${formatSpan(edge.medianGapSeconds)} apart${edge.tooFast ? `, ${edge.tooFast} too fast to be one person` : ''}`
          return (
            <g key={key} opacity={opacity} className="transition-opacity duration-200">
              <title>{title}</title>
              <path
                d={`M ${sx} ${sy} Q ${cx} ${cy} ${ex} ${ey}`}
                fill="none"
                stroke={TONE_COLOR[tone]}
                strokeWidth={isActive ? width + 1.5 : width}
                strokeLinecap="round"
                markerEnd={`url(#mv-arrow-${tone})`}
              />
              {edge.count >= 2 && (
                <g transform={`translate(${mx}, ${my})`}>
                  <rect x={-10} y={-8} width={20} height={16} rx={8} fill="var(--card)" stroke={TONE_COLOR[tone]} strokeWidth={1} />
                  <text textAnchor="middle" y={3.5} className="fill-foreground font-mono" style={{ fontSize: 10 }}>{edge.count}</text>
                </g>
              )}
            </g>
          )
        })}

        {nodes.map((node) => {
          const visited = node.stays > 0
          const isActive = activeStay !== null && (activeStay.placeId === node.id || activeStay.fromPlaceId === node.id)
          // Labels sit outside the ring so edges never run through them.
          const cos = Math.cos(node.angle)
          const anchor = Math.abs(cos) < 0.3 ? 'middle' : cos > 0 ? 'start' : 'end'
          const tx = anchor === 'middle' ? node.x : node.x + (cos > 0 ? 1 : -1) * (node.r + 6)
          const ty = anchor === 'middle' ? node.y + (Math.sin(node.angle) > 0 ? node.r + 14 : -node.r - 8) : node.y + 4
          return (
            <g
              key={node.id}
              role="button"
              tabIndex={visited ? 0 : -1}
              aria-label={`${node.label}: ${node.stays} ${node.stays === 1 ? 'stay' : 'stays'}`}
              className={cn('outline-none', visited ? 'cursor-pointer' : 'cursor-default')}
              opacity={dim && !isActive ? 0.35 : 1}
              onClick={() => { const i = firstStayAt(node.id); if (i !== undefined) onSelect(i) }}
              onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { const i = firstStayAt(node.id); if (i !== undefined) onSelect(i) } }}
            >
              <title>{`${node.label}${node.cameraIds.length > 1 ? ` (${node.cameraIds.join(', ')})` : ''}: ${node.stays} ${node.stays === 1 ? 'stay' : 'stays'}`}</title>
              <circle
                cx={node.x}
                cy={node.y}
                r={node.r}
                fill={isActive ? 'var(--color-info)' : visited ? 'color-mix(in oklch, var(--color-info) 22%, var(--card))' : 'var(--card)'}
                stroke={visited ? 'var(--color-info)' : 'var(--border)'}
                strokeWidth={isActive ? 3 : 2}
              />
              {visited && (
                <text x={node.x} y={node.y + 3.5} textAnchor="middle" className="font-mono font-semibold" style={{ fontSize: 10, fill: isActive ? 'var(--background)' : 'var(--foreground)' }}>
                  {node.stays}
                </text>
              )}
              <text x={tx} y={ty} textAnchor={anchor} className={cn('font-mono', visited ? 'fill-foreground' : 'fill-muted-foreground')} style={{ fontSize: 11 }}>
                {node.label}
              </text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}

/* -------------------------------------------------------------------------------------------------------- timeline */

const IST_OFFSET_MS = 5.5 * 3600_000
const TICK_STEPS = [5, 10, 30, 60, 120, 180, 360, 720, 1440].map((m) => m * 60_000)

function niceTicks(t0: number, t1: number): number[] {
  const span = Math.max(t1 - t0, 60_000)
  const step = TICK_STEPS.find((s) => span / s <= 8) ?? TICK_STEPS[TICK_STEPS.length - 1]
  const ticks: number[] = []
  for (let t = Math.ceil((t0 + IST_OFFSET_MS) / step) * step - IST_OFFSET_MS; t <= t1; t += step) ticks.push(t)
  return ticks
}

function confidenceStrength(avg: number): number {
  return 0.35 + 0.65 * Math.min(1, Math.max(0, (avg - 50) / 40))
}

function describeStay(stay: Stay, place?: Place): string {
  const time = `${formatClockMs(stay.start)}${stay.end > stay.start ? ` – ${formatClockMs(stay.end)}` : ''}`
  return `${place?.label ?? stay.placeId}, ${time}, ${stay.sightings} ${stay.sightings === 1 ? 'sighting' : 'sightings'}, average ${Math.round(stay.avgConfidence)}%${stay.tooFast ? ', reached too fast' : ''}`
}

const ZOOMS = [
  { id: 'all', label: 'All', ms: null },
  { id: '6h', label: 'Last 6 h', ms: 6 * 3600_000 },
  { id: '1h', label: 'Last 1 h', ms: 3600_000 },
] as const

function StayTimeline({ stays, placeById, active, onSelect }: { stays: Stay[]; placeById: Map<string, Place>; active: number | null; onSelect: (i: number) => void }) {
  const [zoom, setZoom] = useState<(typeof ZOOMS)[number]['id']>('all')
  const fullStart = stays.length ? stays[0].start : 0
  const fullEnd = stays.length ? Math.max(...stays.map((s) => s.end)) : 0
  const fullSpan = fullEnd - fullStart
  const zoomMs = ZOOMS.find((z) => z.id === zoom)?.ms ?? null
  // The busy hours are often a small part of a long window, so the end of the window can be enlarged.
  const t0 = zoomMs !== null ? Math.max(fullStart, fullEnd - zoomMs) : fullStart
  const t1 = fullEnd
  const visible = useMemo(() => stays.filter((s) => s.end >= t0), [stays, t0])
  const lanes = useMemo(() => {
    const order: string[] = []
    for (const stay of visible) if (!order.includes(stay.placeId)) order.push(stay.placeId)
    return order
  }, [visible])

  if (stays.length === 0) {
    return (
      <div className="rounded-lg border border-border/60 bg-card/30 p-4">
        <TimelineTitle />
        <p className="py-4 text-center text-xs text-muted-foreground">No sightings left after the filters above.</p>
      </div>
    )
  }
  const span = Math.max(t1 - t0, 60_000)
  const pct = (t: number) => ((Math.max(t, t0) - t0) / span) * 100
  const ticks = niceTicks(t0, t1)

  return (
    <div className="shrink-0 rounded-lg border border-border/60 bg-card/30 p-4">
      <div className="flex items-center justify-between gap-3">
        <TimelineTitle />
        <div className="flex items-center gap-1" role="group" aria-label="Timeline zoom">
          {ZOOMS.filter((z) => z.ms === null || fullSpan > z.ms * 1.2).map((z) => (
            <button
              key={z.id}
              type="button"
              aria-pressed={zoom === z.id}
              onClick={() => setZoom(z.id)}
              className={cn(
                'rounded border px-1.5 py-0.5 text-[10px] transition-colors',
                zoom === z.id ? 'border-info/40 bg-info/15 text-info' : 'border-border text-muted-foreground hover:bg-muted hover:text-foreground',
              )}
            >
              {z.label}
            </button>
          ))}
        </div>
      </div>
      <div className="mt-3 flex">
        <div className="w-32 shrink-0 pt-6">
          {lanes.map((placeId) => (
            <div key={placeId} className="flex h-6 items-center truncate pr-2 text-[10px] text-muted-foreground" title={placeById.get(placeId)?.label}>
              {placeById.get(placeId)?.label ?? placeId}
            </div>
          ))}
        </div>
        <div className="relative min-w-0 flex-1">
          <div className="relative h-6">
            {ticks.map((t, i) => {
              const midnight = formatClockMs(t) === '00:00'
              return (
                <span key={t} className="absolute top-0 -translate-x-1/2 whitespace-nowrap text-center font-mono text-[9px] leading-tight text-muted-foreground" style={{ left: `${pct(t)}%` }}>
                  {formatClockMs(t)}
                  {(i === 0 || midnight) && <span className="block text-[8px] opacity-70">{formatDayMs(t)}</span>}
                </span>
              )
            })}
          </div>
          <div className="relative overflow-hidden rounded border border-border/40 bg-background/40">
            {ticks.map((t) => (
              <i key={t} className="absolute inset-y-0 w-px bg-border/40" style={{ left: `${pct(t)}%` }} />
            ))}
            {lanes.map((placeId) => (
              <div key={placeId} className="relative h-6 border-b border-border/20 last:border-b-0">
                {visible.filter((s) => s.placeId === placeId).map((stay) => {
                  const isActive = active === stay.index
                  const label = describeStay(stay, placeById.get(stay.placeId))
                  return (
                    <button
                      key={stay.index}
                      type="button"
                      aria-label={label}
                      title={label}
                      onClick={() => onSelect(stay.index)}
                      className={cn(
                        'absolute top-1 h-4 min-w-[5px] rounded-sm transition-shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-info',
                        isActive && 'z-10 ring-2 ring-foreground',
                        stay.tooFast && !isActive && 'ring-2 ring-destructive',
                      )}
                      style={{
                        left: `${pct(stay.start)}%`,
                        width: `${Math.max(0, pct(stay.end) - pct(stay.start))}%`,
                        background: `color-mix(in oklch, var(--color-info) ${Math.round(confidenceStrength(stay.avgConfidence) * 100)}%, transparent)`,
                      }}
                    />
                  )
                })}
              </div>
            ))}
          </div>
        </div>
      </div>
      <p className="mt-2 pl-32 text-[10px] text-muted-foreground">Bar length is time spent; stronger colour is higher confidence; a red outline marks a stay reached too fast to be one person.</p>
    </div>
  )
}

function TimelineTitle() {
  return (
    <h3 className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
      <History className="size-3.5" /> Movement Timeline
    </h3>
  )
}

/* ------------------------------------------------------------------------------------------------------------- log */

function StayLog({ stays, placeById, active, onSelect }: { stays: Stay[]; placeById: Map<string, Place>; active: number | null; onSelect: (i: number) => void }) {
  const refs = useRef<(HTMLDivElement | null)[]>([])
  useEffect(() => {
    if (active !== null) refs.current[active]?.scrollIntoView({ block: 'nearest' })
  }, [active])

  return (
    <div className="flex min-h-[300px] flex-col overflow-hidden rounded-lg border border-border/60 bg-card/30">
      <div className="border-b border-border/60 bg-card/50 p-3">
        <h3 className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
          <Activity className="size-3.5" /> Event Log
          <span className="ml-auto font-mono text-[10px] normal-case tracking-normal">{stays.length} {stays.length === 1 ? 'stay' : 'stays'}</span>
        </h3>
      </div>
      <div className="flex flex-1 flex-col gap-1 overflow-y-auto p-3">
        {stays.length === 0 && <div className="py-8 text-center text-xs text-muted-foreground">No events available.</div>}
        {stays.map((stay, i) => {
          const isActive = active === stay.index
          const place = placeById.get(stay.placeId)
          const from = stay.fromPlaceId ? placeById.get(stay.fromPlaceId) : undefined
          const minutes = stay.end > stay.start ? formatSpan((stay.end - stay.start) / 1000) : null
          return (
            <div
              key={stay.index}
              ref={(el) => { refs.current[stay.index] = el }}
              role="button"
              tabIndex={0}
              aria-pressed={isActive}
              onClick={() => onSelect(stay.index)}
              onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(stay.index) } }}
              className={cn(
                'relative flex cursor-pointer gap-3 rounded-md border border-transparent p-2.5 outline-none transition-colors focus-visible:ring-2 focus-visible:ring-info',
                isActive ? 'border-info/20 bg-info/10' : 'hover:bg-muted/50',
              )}
            >
              {i < stays.length - 1 && <div className={cn('absolute bottom-[-10px] left-[15px] top-[22px] w-px', isActive ? 'bg-info/50' : 'bg-border')} />}
              <div className={cn('z-10 mt-1.5 size-2.5 shrink-0 rounded-full', stay.tooFast ? 'bg-destructive' : isActive ? 'bg-info' : 'bg-muted-foreground')} />
              <div className="flex w-full min-w-0 flex-col gap-0.5">
                <div className="flex items-center gap-2">
                  <span className={cn('whitespace-nowrap font-mono text-xs', isActive ? 'font-semibold text-foreground' : 'text-muted-foreground')}>
                    {formatTimeMs(stay.start)}
                    {stay.end > stay.start && <> → {formatTimeMs(stay.end)}</>}
                  </span>
                  <span className="ml-auto flex shrink-0 gap-1">
                    {stay.tooFast && (
                      <span className="rounded bg-destructive/15 px-1.5 py-px text-[9px] font-semibold uppercase tracking-wide text-destructive" title={`Reached ${place?.label} ${formatSpan(stay.gapSeconds ?? 0)} after being seen at ${from?.label}. One person cannot move that fast.`}>
                        Too fast
                      </span>
                    )}
                    {stay.weak && (
                      <span className="rounded bg-warning/15 px-1.5 py-px text-[9px] font-semibold uppercase tracking-wide text-warning" title={`Every sighting here is under ${WEAK_CONFIDENCE}% confidence`}>
                        Weak
                      </span>
                    )}
                  </span>
                </div>
                <p className="text-[11px] font-semibold uppercase tracking-wider text-foreground">
                  {i === 0 ? 'First detection' : stay.isMove ? 'Camera transition' : 'Seen again'}
                </p>
                <p className="font-mono text-[11px] text-muted-foreground">
                  {stay.isMove && from ? (
                    <>{from.label} <ArrowRight className="mx-0.5 inline size-3" /> {place?.label}</>
                  ) : (
                    place?.label
                  )}
                </p>
                <p className="text-[10px] text-muted-foreground">
                  {stay.sightings} {stay.sightings === 1 ? 'sighting' : 'sightings'}{minutes && <> over {minutes}</>} · confidence {Math.round(stay.avgConfidence)}%
                  {stay.sightings > 1 && <> ({Math.round(stay.minConfidence)}–{Math.round(stay.maxConfidence)}%)</>}
                  {stay.cameraIds.length > 1 && <> · {stay.cameraIds.length} cameras</>}
                </p>
                {stay.gapSeconds !== undefined && (
                  <p className="mt-0.5 border-t border-border/50 pt-1 text-[10px] text-muted-foreground">
                    {stay.isMove ? 'Arrived' : 'Back after'} <span className="text-foreground">{formatSpan(stay.gapSeconds)}</span>
                    {stay.isMove ? ' after last seen at the previous place' : ' without a sighting'}
                  </p>
                )}
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
