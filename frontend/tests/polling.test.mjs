import assert from 'node:assert/strict'
import test from 'node:test'
import { startPolling } from '../src/polling.ts'

test('an active job that becomes terminal stops polling', async () => {
  const statuses = ['RUNNING', 'FAILED']
  const seen = []
  const stop = startPolling({
    interval: 1,
    load: async () => statuses.shift(),
    onResult: result => seen.push(result),
    onError: assert.fail,
    shouldPoll: result => result === 'RUNNING',
    isTransient: () => false,
  })
  await new Promise(resolve => setTimeout(resolve, 30))
  stop()
  assert.deepEqual(seen, ['RUNNING', 'FAILED'])
})

test('network interruption retries at bounded exponential delays', async context => {
  context.mock.timers.enable({ apis: ['setTimeout'] })
  const errors = []
  const stop = startPolling({
    interval: 100,
    load: async () => { throw new TypeError('Disconnected') },
    onResult: assert.fail,
    onError: error => errors.push(error),
    isTransient: () => true,
  })
  await Promise.resolve()
  for (const delay of [1000, 2000, 4000]) {
    context.mock.timers.tick(delay - 1)
    await Promise.resolve()
    const count = errors.length
    context.mock.timers.tick(1)
    await Promise.resolve()
    assert.equal(errors.length, count + 1)
  }
  context.mock.timers.tick(60_000)
  await Promise.resolve()
  assert.equal(errors.length, 4)
  stop()
})

test('unmount aborts an in-flight request and ignores its result', async () => {
  let signal, complete
  const stop = startPolling({
    interval: 1,
    load: value => { signal = value; return new Promise(resolve => { complete = resolve }) },
    onResult: assert.fail,
    onError: assert.fail,
    isTransient: () => true,
  })
  stop()
  assert.equal(signal.aborted, true)
  complete('COMPLETED')
  await Promise.resolve()
})
