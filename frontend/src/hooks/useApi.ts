import { useCallback, useEffect, useState } from 'react'

export function useApi<T>(
  apiCall: () => Promise<T>,
  immediate = true,
) {
  const [data, setData] = useState<T | null>(null)
  const [loading, setLoading] = useState(immediate)
  const [error, setError] = useState<Error | null>(null)

  const execute = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const result = await apiCall()
      setData(result)
      return result
    } catch (err: any) {
      setError(err instanceof Error ? err : new Error(String(err)))
      throw err
    } finally {
      setLoading(false)
    }
  }, [apiCall])

  if (immediate) {
    useEffect(() => {
      execute()
    }, [execute])
  }

  return { data, loading, error, refetch: execute }
}
