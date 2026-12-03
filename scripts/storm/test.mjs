#!/usr/bin/env node
// Local launcher for running Next.js test suites horizontally across Storm runner sandboxes.
//
// Examples:
//   pnpm test-storm --sandboxes 14 --type e2e
//   pnpm test-storm --sandboxes 14 --test-pattern "^test/(development|e2e)/"
//   pnpm test-storm --sandboxes 5 --test-pattern "^test/e2e/.*(cache-components|use-cache)"
//   pnpm test-storm --sandboxes 4 --mode start --bundler turbo --type e2e
//   pnpm test-storm test/e2e/app-dir/actions/
//   pnpm test-storm --plan-only --sandboxes 14 --type e2e

import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { resolveTestTargets, toRepoRelativePath } from './run-tests.mjs'

const scriptDir = path.dirname(fileURLToPath(import.meta.url))
const REPO_ROOT = path.resolve(scriptDir, '../..')

const STORM_VALUE_FLAGS = new Set([
  '--sandboxes',
  '--scope',
  '--project',
  '-p',
  '--credential',
  '--keep-sandbox',
  '--runner',
])
const STORM_BOOL_FLAGS = new Set(['--plan-only', '--show-output', '--verbose'])

const TEST_VALUE_FLAGS = new Set([
  '--mode',
  '--bundler',
  '--type',
  '--test-pattern',
  '--timings-file',
])
const TEST_BOOL_FLAGS = new Set(['--experimental'])
const BUILD_BOOL_FLAGS = new Set(['--fast-bundle'])

function printHelp() {
  console.log(`Usage: pnpm test-storm [storm options] [build options] [test options] [test paths...]

Storm options (forwarded to \`storm exec\`):
  --sandboxes <N>       Run across N runner sandboxes in parallel (1-32)
  --plan-only           Print the run plan without starting sandboxes
  --keep-sandbox <dur>  Keep single runner sandbox alive after exit (e.g. 30m)
  --show-output         Stream step output (single-sandbox runs only)
  --verbose             Verbose Storm output
  --scope <team>        Override Vercel team scope
  --project <name>      Override Vercel project
  --credential <src>    Credential source (mint | github-actions | vercel-oidc)
  --runner <kind>       Override runner (launch-machine)

Opt-in fast build options (apply to packages/next/src/ incremental builds):
  --fast-bundle         Only rebuild the 10 Rspack runtime bundles matching --bundler (instead of all 18)

Test options (forwarded to scripts/storm/run-tests.mjs):
  --mode <dev|start>              Test mode (default: dev)
  --bundler <turbo|webpack|rspack> Bundler (default: turbo)
  --type <e2e|development|production> Test suite type
  --test-pattern <regex>          Regex matched against repo-relative test paths
  --timings-file <path>           Timings JSON (default: storm-test-timings.json)
  --experimental                  Enable __NEXT_CACHE_COMPONENTS=true

Examples:
  pnpm test-storm --sandboxes 14 --type e2e
  pnpm test-storm --fast-bundle --sandboxes 8 --test-pattern "^test/development/acceptance-app/"
  pnpm test-storm --sandboxes 5 --test-pattern "^test/e2e/.*(cache-components|use-cache)"
  pnpm test-storm test/e2e/app-dir/no-duplicate-headers-next-config/no-duplicate-headers-next-config.test.ts`)
}

export function buildStormInvocation(argv, repoRoot = REPO_ROOT) {
  const stormArgs = ['exec']
  const testArgs = []
  const positionalTests = []
  let hasSandboxes = false
  let fastBundle = false
  let bundler = 'turbo'
  let usedDoubleDash = false

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]
    if (STORM_VALUE_FLAGS.has(arg)) {
      const value = argv[++i]
      if (value === undefined) {
        throw new Error(`Missing value for ${arg}`)
      }
      if (arg === '--sandboxes') hasSandboxes = true
      stormArgs.push(arg, value)
    } else if (STORM_BOOL_FLAGS.has(arg)) {
      stormArgs.push(arg)
    } else if (BUILD_BOOL_FLAGS.has(arg)) {
      if (arg === '--fast-bundle') fastBundle = true
    } else if (TEST_VALUE_FLAGS.has(arg)) {
      const value = argv[++i]
      if (value === undefined) {
        throw new Error(`Missing value for ${arg}`)
      }
      if (arg === '--bundler') bundler = value
      if (arg === '--timings-file') {
        const relTimingsFile = toRepoRelativePath(value, repoRoot)
        if (!fs.existsSync(path.resolve(repoRoot, relTimingsFile))) {
          throw new Error(`Timings file does not exist: ${value}`)
        }
        testArgs.push(arg, relTimingsFile)
      } else {
        testArgs.push(arg, value)
      }
    } else if (TEST_BOOL_FLAGS.has(arg)) {
      testArgs.push(arg)
    } else if (arg === '--') {
      usedDoubleDash = true
      positionalTests.push(...argv.slice(i + 1))
      break
    } else if (arg.startsWith('-')) {
      throw new Error(`Unknown option: ${arg}`)
    } else {
      positionalTests.push(arg)
    }
  }

  if (positionalTests.length > 0) {
    resolveTestTargets(positionalTests, repoRoot)
    const normalizedTargets = positionalTests.map((target) =>
      toRepoRelativePath(target, repoRoot)
    )
    if (
      usedDoubleDash ||
      normalizedTargets.some((target) => target.startsWith('-'))
    ) {
      testArgs.push('--', ...normalizedTargets)
    } else {
      testArgs.push(...normalizedTargets)
    }
  }

  if (hasSandboxes) {
    testArgs.unshift('--group', '{sandbox+1}/{sandboxes}')
  }

  const envOverrides = {}
  if (fastBundle) {
    envOverrides.STORM_NEXT_FAST_BUNDLE = '1'
    envOverrides.STORM_NEXT_BUNDLER = bundler
  }

  return {
    finalArgs: [
      ...stormArgs,
      '--',
      'node',
      'scripts/storm/run-tests.mjs',
      ...testArgs,
    ],
    envOverrides,
  }
}

function main() {
  const argv = process.argv.slice(2)
  if (argv.length === 0 || argv.includes('--help') || argv.includes('-h')) {
    printHelp()
    process.exit(0)
  }

  let invocation
  try {
    invocation = buildStormInvocation(argv, REPO_ROOT)
  } catch (err) {
    console.error(err.message)
    process.exit(2)
  }

  const stormBin = path.join(REPO_ROOT, 'node_modules/.bin/storm')
  const res = spawnSync(stormBin, invocation.finalArgs, {
    cwd: REPO_ROOT,
    env: { ...process.env, ...invocation.envOverrides },
    stdio: 'inherit',
  })

  if (res.signal) {
    process.kill(process.pid, res.signal)
  }
  process.exit(res.status ?? 1)
}

function isMainModule() {
  if (!process.argv[1]) return false
  try {
    return (
      fs.realpathSync(process.argv[1]) ===
      fs.realpathSync(fileURLToPath(import.meta.url))
    )
  } catch {
    return false
  }
}

if (isMainModule()) {
  main()
}
