type Options<T> = {
  interval: number
  load: (signal: AbortSignal) => Promise<T>
  onResult: (result: T) => void
  onError: (error: unknown) => void
  shouldPoll?: (result: T) => boolean
  isTransient: (error: unknown) => boolean
}

export function startPolling<T>(options: Options<T>): () => void {
  const controller = new AbortController()
  let timer: ReturnType<typeof setTimeout> | undefined
  let attempts = 0
  async function request() {
    try {
      const result = await options.load(controller.signal)
      if (controller.signal.aborted) return
      attempts = 0
      options.onResult(result)
      if (options.interval && (!options.shouldPoll || options.shouldPoll(result))) {
        timer = setTimeout(request, options.interval)
      }
    } catch (error) {
      if (controller.signal.aborted) return
      options.onError(error)
      if (options.isTransient(error) && attempts < 3) timer = setTimeout(request, 1000 * 2 ** attempts++)
    }
  }
  void request()
  return () => { controller.abort(); clearTimeout(timer) }
}
