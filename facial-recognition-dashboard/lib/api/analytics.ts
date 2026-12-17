import { authFetch, handleResponse, strOrEmpty, numOrZero } from './config';
import type { SystemKpis, FootfallBucket, SubjectTrajectory, MovementNetwork, DuplicateCandidate, DemographicSlice, AttendanceRecord, SubjectIntelligence, TemporalAnomalyEvent } from '../types';
import { toIstIsoString } from '../format';

import { adaptKpis, adaptFootfallBucket, adaptSubjectTrajectory, adaptDuplicateCandidate, adaptDemographicSlice, adaptAttendanceRecord } from './adapters';

export const fetchKpis = async (source?: string, batchId?: string): Promise<SystemKpis> => {
  const params = new URLSearchParams()
  if (source) params.append('source', source)
  if (batchId) params.append('batch_id', batchId)
  const qs = params.toString() ? `?${params.toString()}` : ''
  const response = await authFetch(`/api/kpis${qs}`)
  const raw = await handleResponse<any>(response)
  try {
    return adaptKpis(raw)
  } catch (e) {
    console.error('adaptKpis failed:', e)
    return adaptKpis({})
  }
}

export const fetchDuplicates = async (): Promise<DuplicateCandidate[]> => {
  const response = await authFetch('/api/analytics/duplicates')
  const raw = await handleResponse<any>(response)
  try {
    const arr = Array.isArray(raw) ? raw : raw?.duplicates ?? []
    return arr
      .map((item: unknown) => {
        try {
          return adaptDuplicateCandidate(item)
        } catch (e) {
          console.error('adaptDuplicateCandidate failed:', e)
          return null
        }
      })
      .filter(Boolean) as DuplicateCandidate[]
  } catch (e) {
    console.error('fetchDuplicates adapter failed:', e)
    return []
  }
}

export type TrajectoryOptions = {
  hours?: number
  /** Window and filters of the forensic search the path belongs to (datetime-local values in IST). */
  from?: string
  to?: string
  cameraIds?: string[]
  gender?: string
  limit?: number
}

export const fetchTrajectory = async (
  profileId?: string,
  options: TrajectoryOptions = {},
): Promise<SubjectTrajectory | null> => {
  const params = new URLSearchParams()
  if (profileId)
    params.append('profileId', profileId)
  if (options.hours !== undefined)
    params.append('hours', String(options.hours))
  if (options.from) params.append('date_from', options.from)
  if (options.to) params.append('date_to', options.to)
  if (options.cameraIds && options.cameraIds.length > 0) params.append('camera_ids', options.cameraIds.join(','))
  if (options.gender && options.gender !== 'all') params.append('gender', options.gender)
  if (options.limit !== undefined) params.append('limit', String(options.limit))
  const qs = params.toString() ? `?${params.toString()}` : ''
  try {
    const response = await authFetch(`/api/analytics/trajectory${qs}`)
    const raw = await handleResponse<any>(response)
    return raw ? adaptSubjectTrajectory(raw) : null
  } catch (e) {
    console.warn('fetchTrajectory failed or empty:', e)
    return null
  }
}

export const fetchFootfall = async (
  days?: number,
  date_from?: Date,
  date_to?: Date,
  source?: string,
  batchId?: string,
): Promise<FootfallBucket[]> => {
  const params = new URLSearchParams()

  if (days !== undefined) {
    params.append('days', String(days))
  }

  if (date_from !== undefined) {
    params.append('date_from', toIstIsoString(date_from))
  }

  if (date_to !== undefined) {
    params.append('date_to', toIstIsoString(date_to))
  }

  if (source) {
    params.append('source', source)
  }

  if (batchId) {
    params.append('batch_id', batchId)
  }

  const qs = params.toString() ? `?${params.toString()}` : ''
  const response = await authFetch(`/api/analytics/footfall${qs}`)
  const raw = await handleResponse<any>(response)
  try {
    const arr = Array.isArray(raw) ? raw : raw?.buckets ?? raw?.footfall ?? []
    return arr
      .map((item: unknown) => {
        try {
          return adaptFootfallBucket(item)
        } catch (e) {
          console.error('adaptFootfallBucket failed:', e)
          return null
        }
      })
      .filter(Boolean) as FootfallBucket[]
  } catch (e) {
    console.error('fetchFootfall adapter failed:', e)
    return []
  }
}

export const fetchGenderDistribution = async (dateFrom?: string, dateTo?: string, source?: string, batchId?: string): Promise<DemographicSlice[]> => {
  const params = new URLSearchParams()
  if (dateFrom) params.append('date_from', dateFrom)
  if (dateTo) params.append('date_to', dateTo)
  if (source) params.append('source', source)
  if (batchId) params.append('batch_id', batchId)
  const query = params.toString() ? `?${params.toString()}` : ''
  const response = await authFetch(`/api/analytics/gender-distribution${query}`)
  const raw = await handleResponse<any>(response)
  try {
    const arr = Array.isArray(raw) ? raw : raw?.distribution ?? raw?.slices ?? []
    return arr
      .map((item: unknown) => {
        try {
          return adaptDemographicSlice(item)
        } catch (e) {
          console.error('adaptDemographicSlice failed:', e)
          return null
        }
      })
      .filter(Boolean) as DemographicSlice[]
  } catch (e) {
    console.error('fetchGenderDistribution adapter failed:', e)
    return []
  }
}

export const fetchAttendance = async (
  days?: number,
  date_from?: Date,
  date_to?: Date,
  source?: string,
  batchId?: string,
): Promise<AttendanceRecord[]> => {
  const params = new URLSearchParams()
  if (days !== undefined) {
    params.append('days', String(days))
  }
  if (date_from !== undefined) {
    params.append('date_from', toIstIsoString(date_from))
  }
  if (date_to !== undefined) {
    params.append('date_to', toIstIsoString(date_to))
  }
  if (source) {
    params.append('source', source)
  }
  if (batchId) {
    params.append('batch_id', batchId)
  }
  
  const qs = params.toString() ? `?${params.toString()}` : ''
  const response = await authFetch(`/api/analytics/attendance${qs}`)
  const raw = await handleResponse<any>(response)
  try {
    const arr = Array.isArray(raw) ? raw : raw?.records ?? raw?.attendance ?? []
    return arr
      .map((item: unknown) => {
        try {
          return adaptAttendanceRecord(item)
        } catch (e) {
          console.error('adaptAttendanceRecord failed:', e)
          return null
        }
      })
      .filter(Boolean) as AttendanceRecord[]
  } catch (e) {
    console.error('fetchAttendance adapter failed:', e)
    return []
  }
}

export const fetchMovementNetwork = async (): Promise<MovementNetwork> => {
  const response = await authFetch('/api/analytics/movement-network')
  const raw = await handleResponse<any>(response)
  try {
    const edges = Array.isArray(raw?.edges) ? raw.edges : []
    return {
      edges: edges.map((edge: any) => ({
        fromCameraId: strOrEmpty(edge.from_camera_id ?? edge.fromCameraId),
        fromCameraName: strOrEmpty(edge.from_camera_name ?? edge.fromCameraName),
        toCameraId: strOrEmpty(edge.to_camera_id ?? edge.toCameraId),
        toCameraName: strOrEmpty(edge.to_camera_name ?? edge.toCameraName),
        count: numOrZero(edge.count),
        lastSeen: strOrEmpty(edge.last_seen ?? edge.lastSeen),
        averageTravelSeconds: numOrZero(edge.average_travel_seconds ?? edge.averageTravelSeconds),
      }))
    }
  } catch (e) {
    console.error('fetchMovementNetwork adapt failed:', e)
    throw e
  }
}



export const fetchSubjectIntelligence = async (subjectId: string): Promise<SubjectIntelligence> => {
  const response = await authFetch(`/api/analytics/subjects/${encodeURIComponent(subjectId)}/intelligence`)
  return await handleResponse<SubjectIntelligence>(response)
}

export const fetchTemporalAnomalies = async (
  limit: number = 50,
  dateFrom?: string,
  dateTo?: string,
  source?: string,
  batchId?: string
): Promise<TemporalAnomalyEvent[]> => {
  const params = new URLSearchParams()
  params.append('limit', String(limit))
  if (dateFrom) params.append('date_from', dateFrom)
  if (dateTo) params.append('date_to', dateTo)
  if (source) params.append('source', source)
  if (batchId) params.append('batch_id', batchId)
  const qs = params.toString() ? `?${params.toString()}` : ''
  const response = await authFetch(`/api/analytics/anomalies/temporal${qs}`)
  return await handleResponse<TemporalAnomalyEvent[]>(response)
}
