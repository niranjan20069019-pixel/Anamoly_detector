import { useCallback, useEffect, useRef, useState } from 'react'

export function usePolling<T>(
  fetchFn: () => Promise<T>,
  options: {
    interval?: number
    enabled?: boolean
    onData?: (data: T) => void
    onError?: (err: any) => void
  } = {}
) {
  const { interval = 2000, enabled = true, onData, onError } = options
  const [data, setData] = useState<T | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<Error | null>(null)
  const timerRef = useRef<number | null>(null)

  const run = useCallback(async () => {
    if (!enabled) return
    setLoading(true)
    try {
      const result = await fetchFn()
      setData(result)
      setError(null)
      setLoading(false)
      onData?.(result)
    } catch (err: any) {
      setError(err instanceof Error ? err : new Error(String(err)))
      setLoading(false)
      onError?.(err)
    }
  }, [fetchFn, enabled, onData, onError])

  useEffect(() => {
    if (!enabled) {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current)
        timerRef.current = null
      }
      return
    }
    run()
    timerRef.current = window.setInterval(run, interval)
    return () => {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current)
        timerRef.current = null
      }
    }
  }, [enabled, interval, run])

  const stop = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current)
      timerRef.current = null
    }
  }, [])

  return { data, loading, error, refetch: run, stop }
}
