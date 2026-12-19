#pragma once
#include "sentryward/result.h"
#include "sentryward/support/analysis_scope.h"
#include "sentryward/algorithm/diagnostics/performance_profile.h"
#include "sentryward/algorithm/diagnostics/ir_size_profile.h"
#include "sentryward/algorithm/diagnostics/memory_profile.h"
#include "config.h"
#include "public_input.h"
#include "execution.h"
#include "lowering.h"
#include "layouts.h"
#include "value_ir.h"
#include "branch_scope_capture.h"
#include "semantic_program.h"
#include "serialization.h"
#include "unit_facts.h"
#include "unit_classes.h"
#include "sentryward/algorithm/checker/unit_quotient.h"
#include "query_log.h"
#include "look_ahead.h"
#include "sentryward/value_ir/operations.h"
#include "sentryward/value_analysis/passes.h"
#include "sentryward/pipeline/pipeline.h"
#include "sentryward/support/heap.h"
#include "sentryward/support/sha256.h"
#if defined(__GLIBC__)
#include <malloc.h>
#include <array>
#endif
#include <bitset>
#include <filesystem>
#include "sentryward/value_analysis/scalar_fold_lowering.h"
#include "sentryward/value_analysis/scalar_fold_failure_codes.h"
#include "sentryward/scalar_fold/graph.h"
#include "sentryward/scalar_fold/artifact.h"
#include "sentryward/reference_guided/production.h"
#include "sentryward/reference_guided/fixed_input.h"
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <sys/resource.h>
#include <thread>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif
namespace ptx = sentryward::frontend::ptx;
namespace alg = sentryward::algorithm;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

#include "run_options.hpp"
#include "run_resources.hpp"
#include "run_lifting.hpp"
#include "run_scalar_analysis.hpp"
#include "run_restarts.hpp"
