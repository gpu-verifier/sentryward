#pragma once
#include <nlohmann/json.hpp>
#include <initializer_list>
#include <set>
#include <string>
#include <string_view>
namespace sentryward::results {
using Json=nlohmann::json;
inline const Json& Rules() { static const Json rules=Json::parse(R"RESULT({"results":["verified","race_free","not_wellsynced","potential_race","invalid_lifecycle","undefined_behavior","equivalence_not_proven","not_equivalent","unsupported","invalid_input","missing_input","timeout","memory_budget_exceeded","analysis_budget_exceeded","allocation_failed","tool_failure"],"legacy":{"race_free":"race_free","equivalent":"verified","not_proven":"equivalence_not_proven","not_equivalent":"not_equivalent","partial_scope_equivalent":"analysis_budget_exceeded","translation_or_supported_fragment_blocked":"unsupported","blocked":"unsupported","not_run":"unsupported","resource_limit":"tool_failure","memory_limit_exceeded":"memory_budget_exceeded","native_resource_limit":"memory_budget_exceeded","internal_error":"tool_failure","implementation_error":"tool_failure","process_failed":"tool_failure","native_process_error":"tool_failure","launch_error":"tool_failure","invalid_process_output":"tool_failure","invalid_or_missing_report":"tool_failure","interrupted":"tool_failure","parser_error":"invalid_input","invalid_configuration":"invalid_input","invalid_input":"invalid_input","input_file_error":"missing_input","output_file_error":"tool_failure","unsafe_lifecycle":"invalid_lifecycle","source_lifecycle_violation":"invalid_lifecycle","program_constraint_violation":"invalid_lifecycle","invalid_event_view":"tool_failure","invalid_source_ir":"tool_failure","event_view_incomplete":"unsupported","source_ir_incomplete":"unsupported","event_view_unsupported":"unsupported","source_ir_unsupported":"unsupported","ptx_execution_unsupported":"unsupported","memory_layout_unsupported":"unsupported","memory_analysis_inconclusive":"unsupported","shared_memory_value_unproven":"unsupported","representation_limit_exceeded":"unsupported","analysis_limit_exceeded":"analysis_budget_exceeded","expression_export_failed":"tool_failure","valid":"verified","extraction_complete":"verified","semantic_complete":"verified","value_view_complete":"verified","expressions_ready":"verified","reference_expressions_ready":"verified","ready":"verified","complete":"verified","value_view_incomplete":"unsupported","branch_scope_incomplete":"unsupported","native_frontend_error":"tool_failure","native_crash":"tool_failure","invalid_native_report":"tool_failure","frontend_unsupported":"unsupported","unresolved_translation":"unsupported","invalid_source":"tool_failure","memory_model_unsupported":"unsupported","synchronization_candidate":"not_wellsynced","race_candidate":"potential_race","resource_exhausted":"allocation_failed","process_resource_limit":"allocation_failed","native_timeout":"timeout","runner_timeout":"timeout","wellsync_timeout":"timeout","validated":"verified","unresolved":"unsupported","not_reached":"unsupported","reference_unsupported":"unsupported"},"diagnostic_codes":{"duplicate-barrier-initialization":"barrier_initialized_multiple_times","cluster_arrive_without_wait":"cluster_barrier_arrive_repeated_without_wait","branch_not_static":"control_predicate_not_static","missing_parameter_value":"control_parameter_value_missing","allocation_identity_unresolved":"allocation_alias_relation_unknown","tma_coordinate_rank_mismatch":"tma_rank_mismatch","tma_element_stride_unsupported":"tma_nonunit_element_stride_unsupported","execution_step_limit_exceeded":"execution_step_budget_exceeded","verification_prerequisite_not_satisfied":"prerequisite_check_not_passed","memory_check":"conflicting_accesses_unordered","unresolved_lifetime_obligation":"lifecycle_order_endpoint_missing"}})RESULT");return rules; }
inline bool IsResult(const std::string& value) { for(const auto& x:Rules()["results"])if(x==value)return true;return false; }
inline std::string Category(const std::string& status,const std::string& reason="",const Json& resource=Json::object()) {
  if(reason=="time_budget" || reason=="reference_capture_timeout" || status=="native_timeout" || status=="runner_timeout" || status=="wellsync_timeout")return "timeout";
  // The call stack is memory: a recursion that needs more of it than the analysis thread has (its
  // depth guards, work_bounds.h) ends as a memory limit, not as an analysis budget.
  if(reason=="rss_limit" || reason=="native_pipeline_memory_limit_exceeded" || reason=="call_stack_limit" ||
     reason=="expression_nesting_limit_exceeded" || reason=="layout_nesting_limit_exceeded" ||
     reason=="domain_refinement_limit_exceeded")return "memory_budget_exceeded";
  if(status=="representation_limit_exceeded" || reason=="representation_limit_exceeded")return "unsupported";
  if(reason=="allocation_failed")return "allocation_failed";
  if(reason=="node_budget" || reason=="iteration_budget" || reason=="work_budget" || reason=="alpha_normalization_context_budget" || reason=="alpha_normalization_node_budget" || reason=="projection_memo_budget" || reason.ends_with("_limit_exceeded"))return "analysis_budget_exceeded";
  if(reason=="inputs_changed_during_run" || reason=="extraction_inputs_changed_during_run" || reason=="unexpected_process_exit" || reason=="invalid_native_result" || reason.starts_with("process_error:"))return "tool_failure";
  if(IsResult(status))return status;
  if(status=="resource_limit") { auto origin=resource.value("origin","");return origin=="configured_budget"?"memory_budget_exceeded":origin=="algorithm_budget"?"analysis_budget_exceeded":origin=="representation"?"unsupported":origin=="allocator"?"allocation_failed":"tool_failure"; }
  return Rules()["legacy"].value(status,"tool_failure");
}
inline Json Failure(const std::string& result,const std::string& code,const std::string& message) {
 return {{"result",result},{"diagnostics",Json::array({{{"code",code},{"message",message}}})},
   {"checks",{{"synchronization","not_run"},{"memory","not_run"},{"equivalence","not_run"}}}};
}

inline void Diagnostics(Json& out) {
 if(!out.contains("diagnostics") || !out["diagnostics"].is_array())return;
 for(auto& d:out["diagnostics"]) {
  if(!d.is_object())continue;
  auto code=d.value("code","diagnostic_code_missing");
  if(Rules()["diagnostic_codes"].contains(code))code=Rules()["diagnostic_codes"][code];
  auto stage=d.contains("stage") && d["stage"].is_string()?d["stage"].get<std::string>():
    out.contains("stage") && out["stage"].is_string()?out["stage"].get<std::string>():std::string("pipeline");
  Json details=d.value("details",Json::object());
  if(!details.is_object())details=Json{{"evidence",std::move(details)}};
  for(auto it=d.begin();it!=d.end();) {
    if(it.key()!="code" && it.key()!="stage" && it.key()!="message" && it.key()!="details") {
      details[it.key()]=std::move(it.value());it=d.erase(it);
    } else ++it;
  }
  if(out.value("result","")=="memory_budget_exceeded" &&
     (code==stage || code=="memory_budget_exceeded" || code=="memory_limit_exceeded" || code.starts_with("semantic_ir.cta") || code.starts_with("source_ir.cta") ||
      code.starts_with("value_ir.cta") || code=="verification.memory")) {
    if(code.starts_with("semantic_ir.cta") || code.starts_with("source_ir.cta") || code.starts_with("value_ir.cta") || code=="verification.memory")stage=code;
    code="process_memory_budget_exceeded";
  }
  if(code=="rss_limit" || code=="native_pipeline_memory_limit_exceeded" || code=="memory_limit_exceeded")
    code="process_memory_budget_exceeded";
  for(auto prefix:{"semantic_ir.cta","source_ir.cta","value_ir.cta"}) {
    if(stage.starts_with(prefix)) {
      auto cta=stage.substr(std::string(prefix).size());
      if(!cta.empty() && cta.find_first_not_of("0123456789")==std::string::npos)details["cta_progress"]=std::stoull(cta);
      else details["cta_progress"]=cta;
      stage=std::string(prefix)=="source_ir.cta"?"event_view_construction":"value_view_construction";
      break;
    }
  }
  if(stage=="verification.memory")stage="memory_check";
  if(code=="process_memory_budget_exceeded")
    for(auto key:{"resource","peak_rss_mib","rss_limit_mib","memory_limit_mib"})if(out.contains(key))details[key]=out[key];
  if(code=="total_definedness_not_proven" || code=="input_access_validity_not_proven")
    for(auto key:{"definedness","access_validity","equivalent_families"})if(out.contains(key))details[key]=out[key];
  if(code=="prerequisite_check_not_passed")
    for(auto key:{"prerequisite_status","prerequisite_result","prerequisite_diagnostics","blocked_stage"})if(out.contains(key))details[key]=out[key];
  d["code"]=code;d["stage"]=stage;
  if(!details.empty())d["details"]=std::move(details);
 }
 for(auto key:{"equivalence","value_analysis"}) {
   if(!out.contains(key) || !out[key].is_object() || !out[key].contains("diagnostics"))continue;
   for(auto& d:out[key]["diagnostics"])if(d.is_object() && d.value("code","")=="prerequisite_check_not_passed") {
     d["details"]["prerequisite_result"]=out.value("result","unsupported");
     d["details"]["prerequisite_checks"]=out.value("checks",Json::object());
     d["details"]["prerequisite_diagnostics"]=out["diagnostics"];
   }
 }
}
// Child reports that Normalize gives their own result/checks/diagnostics.
inline constexpr const char* kSections[]={"equivalence","value_analysis","scalar_fold","expression_export","partial_report","native_result","partial_native_result","expression_diagnostic"};
// Mutates only report metadata and bounded child reports. Witnesses/expression DAGs
// are not traversed or copied; work is linear in report/diagnostic metadata.
inline void Normalize(Json& out,const std::string& operation="") {
 if(!out.is_object()){out=Failure("tool_failure","invalid_result_object","Expected a JSON object");return;}
 const auto normalize_sections=[&] {
   for(auto key:kSections)
     if(out.contains(key) && out[key].is_object() && (out[key].contains("status") || out[key].contains("result")))Normalize(out[key],key);
 };
 if(out.contains("result") && IsResult(out.value("result","")) && !out.contains("status") && out.contains("diagnostics") && out.contains("checks") && out.contains("scope") && !out.contains("reason") && !out.contains("message")) {
   if(!out["diagnostics"].is_array())out=Failure("tool_failure","invalid_result_contract","Unknown result or missing diagnostics");
   normalize_sections();
   Diagnostics(out);
   return;
 }
 for(auto key:{"stage","blocked_stage","active_stage"})if(out.contains(key) && out[key].is_null())out.erase(key);
 const auto status=out.value("status",out.value("result",std::string("internal_error")));
 auto reason=out.value("reason",std::string{});
 if(reason.empty())for(auto key:{"rejection","error","diagnostic"})
   if(out.contains(key) && out[key].is_object() && !out[key].value("code",std::string{}).empty()){reason=out[key]["code"];break;}
 const auto stage=out.value("stage",out.value("blocked_stage",out.value("active_stage",std::string(operation=="equivalence"?"equivalence_check":"pipeline"))));
 auto result=Category(status,reason,out.value("resource",Json::object()));
 // A skipped equivalence check (no reference) keeps the synchronization verdict; only the
 // equivalence section has this status.
 if(operation=="equivalence" && status=="skipped")result="race_free";
 out.erase("status");out.erase("result");out.erase("reason");
 if(out.contains("numerical_status")){out["numerical_result"]=Category(out.value("numerical_status",""));out.erase("numerical_status");}
 Json diagnostics=out.contains("diagnostics") && out["diagnostics"].is_array()?std::move(out["diagnostics"]):Json::array();
 if(status=="invalid_source_ir" || status=="invalid_event_view" || status=="invalid_source")
   for(const auto& d:diagnostics)if(d.is_object() && (d.value("code","")=="duplicate-barrier-initialization" || d.value("code","")=="barrier_initialized_multiple_times"))result="invalid_lifecycle";
 if(status=="blocked" && reason=="verification_prerequisite_not_satisfied")result=Category(out.value("prerequisite_status","unsupported"));
 if(status=="partial_scope_equivalent"){result="analysis_budget_exceeded";reason="output_family_budget_exceeded";}
 if(status=="resource_limit" && result=="tool_failure" && reason.empty())reason="unclassified_resource_limit";
 Json checks=out.value("checks",Json::object());
 const bool kernel=operation=="kernel_verification" || operation=="verification" || out.value("mode","")=="verify";
 for(auto key:{"synchronization","memory","equivalence"})if(!checks.contains(key))checks[key]=kernel && std::string(key)!="equivalence"?"not_run":"not_requested";
 const auto verified=out.value("verification_status",std::string{});
 out.erase("verification_status");
 if(verified=="race_free" || status=="race_free" || status=="potential_race" || status=="memory_analysis_inconclusive") {
   checks["synchronization"]="passed";
   checks["memory"]=status=="potential_race"?"failed":out.value("memory_analysis_complete",false)?"passed":"incomplete";
 } else if(status=="not_wellsynced") {checks["synchronization"]="failed";checks["memory"]="not_run";checks["equivalence"]="not_run";}
 else if(out.value("mode","")=="verify" || out.contains("verification_performed")){checks["synchronization"]="incomplete";checks["memory"]="not_run";}
 if(!verified.empty())out["verification_result"]=Category(verified);
 normalize_sections();
 if(operation=="equivalence" || status=="equivalent" || status=="not_proven" || status=="not_equivalent" || status=="partial_scope_equivalent" || status=="translation_or_supported_fragment_blocked") {
   // Reachable undefined behavior: the kernel's outputs are undefined, so no equivalence is checked.
   // Without a reference the check is skipped: its result keeps the synchronization verdict.
   checks["equivalence"]=result=="verified"?"passed":result=="not_equivalent"?"failed":status=="skipped"?"not_requested":status=="blocked" || status=="missing_input" || reason=="verification_prerequisite_not_satisfied" ||
     result=="undefined_behavior"?"not_run":"incomplete";
   // Equal domains and equal values suffice; total definedness is separate.
   if(result=="verified" && out.value("definedness",Json::object()).value("status","")=="not_proven")
     diagnostics.push_back({{"code","total_definedness_not_proven"},{"stage","equivalence_check"}});
   if(result=="verified" && out.value("access_validity","")=="not_proven") {
     result="equivalence_not_proven";reason="input_access_validity_not_proven";checks["equivalence"]="incomplete";
   }
 }
 if(out.contains("equivalence") && out["equivalence"].is_object() && out["equivalence"].contains("result")) {
   auto& eq=out["equivalence"];
   checks["equivalence"]=eq.value("checks",Json::object()).value("equivalence","not_run");
   if(checks["synchronization"]=="passed" && checks["memory"]=="passed" && (result=="race_free" || result=="verified")) {
     result=eq["result"];
     for(const auto& d:eq["diagnostics"])diagnostics.push_back(d);
   }
 }
 bool success=false;
 for(auto s:{"race_free","equivalent","verified","valid","extraction_complete","semantic_complete","value_view_complete","expressions_ready","reference_expressions_ready","ready","complete"})if(status==s)success=true;
 if(!reason.empty() || out.contains("message") || (!success && diagnostics.empty())) {
   Json d={{"code",reason.empty()?(result=="memory_budget_exceeded"?std::string("process_memory_budget_exceeded"):status):reason},{"stage",stage}};
   for(auto key:{"rejection","error","diagnostic"})
     if(out.contains(key) && out[key].is_object() && out[key].value("code","")==d.value("code",""))
       for(auto it=out[key].begin();it!=out[key].end();++it)d[it.key()]=it.value();
   if(out.contains("message"))d["message"]=std::move(out["message"]);
   for(auto key:{"location","path","resource","details"})if(out.contains(key))d[key]=out[key];
   bool same=false;
   for(const auto& old:diagnostics)if(old.is_object() && old.value("code","")==d.value("code",""))same=true;
   if(diagnostics.empty() || (!reason.empty() && reason!="unsafe-lifecycle" && !same))diagnostics.insert(diagnostics.begin(),std::move(d));
 }
 out.erase("message");
 for(auto& d:diagnostics)if(d.is_object() && !d.contains("stage"))d["stage"]=stage;
 for(const auto& d:diagnostics)if(d.is_object() && (d.value("code","")=="unexpected_exception" || d.value("code","")=="active_thread_context_missing"))result="tool_failure";
 out["result"]=result;out["diagnostics"]=std::move(diagnostics);out["checks"]=std::move(checks);
 Diagnostics(out);
 if(out.contains("scope") && out["scope"].is_string())out["scope"]=Json{{"kind",out["scope"]}};
 if(!out.contains("scope") || !out["scope"].is_object())out["scope"]=Json::object();
 if(!out["scope"].contains("operation"))out["scope"]["operation"]=operation.empty()?(out["checks"]["synchronization"]!="not_requested"?"verification":"analysis"):operation;
}
inline Json Report(Json report,const std::string& operation=""){Normalize(report,operation);return report;}

// Public stage of an internal stage name: the user input, the synchronization
// check (well-synchronization, memory races, lifecycle), the equivalence check
// (value analysis, scalar fold, reference import and comparison) or the pipeline.
inline std::string PublicStage(const std::string& s) {
 const auto starts=[&](std::initializer_list<const char*> prefixes){for(auto p:prefixes)if(s.starts_with(p))return true;return false;};
 if(s=="input_validation" || s=="input_configuration" || s=="cli_arguments" || s=="file_io" || s=="ptx_parser" || s=="launch_binding" || s.starts_with("ptx_input"))return "input";
 if(s=="memory_effect_binding" || starts({"value_","semantic_ir","scalar_","expression","equivalence","reference_","left_","right_"}) || s.ends_with("_s"))return "equivalence";
 if(starts({"ptx_execution","source_ir","event_view","memory_","synchronization","lifecycle","cluster_","shared_memory","verification","frontend"}))return "synchronization";
 return "pipeline";
}
// The public top-level fields and the witness fields under "evidence" (sentryward/results.py
// PUBLIC_FIELDS and EVIDENCE_FIELDS); everything else moves under "internal".
inline const std::set<std::string> kPublicFields={"schema","scope","result","checks","diagnostics","warnings","warning_count",
  "warning_samples_truncated","warnings_complete","assumptions","assumption_dependent","assumption_reporting","assumption_hints",
  "frontend_assumptions","verification_limitations","pipeline_elapsed_seconds","elapsed_seconds","peak_rss_mib","rss_limit_mib",
  "wellsync_timeout_seconds","whole_pipeline_timeout_seconds","resource","timeout_scope"};
inline const std::set<std::string> kEvidenceFields={"races","race_count","race_samples_truncated","failed_required_orders",
  "failed_required_orders_count","failed_required_orders_sample_limit","failed_required_orders_truncated","counterexample",
  "rejection","rejection_kind","source_events","synthetic_events","source_event_scope","provenance_events_total",
  "unmapped_witness_events","witness_event_list_limit","witness_event_lists_truncated","unsupported_memory_pair",
  "equivalence_counterexample"};
// Whether a report already has the published form (as results.py is_public): it has an
// "internal" or "evidence" section, or only public fields and exactly the two public checks.
inline bool IsPublic(const Json& out) {
 if(!out.is_object())return false;
 if(out.contains("internal") || out.contains("evidence"))return true;
 if(!out.contains("checks") || !out["checks"].is_object() || out["checks"].size()!=2 ||
    !out["checks"].contains("synchronization") || !out["checks"].contains("equivalence"))return false;
 for(auto it=out.begin();it!=out.end();++it)
   if(!kPublicFields.contains(it.key()) && !it.key().starts_with("_"))return false;
 return true;
}
// Internal sections keep their diagnostics but no conclusion of their own.
inline void StripSections(Json& section) {
 for(auto key:kSections)if(section.contains(key) && section[key].is_object()) {
   auto& child=section[key];
   child.erase("result");child.erase("checks");child.erase("scope");
   StripSections(child);
 }
}
// Projects a normalized report onto the public contract (docs/output-json.md):
// two checks, diagnostics with public stages, failure evidence, assumptions and
// resource figures; everything else moves under "internal". Linear in the number
// of top-level fields and diagnostics; large values are moved, not copied.
inline void Publish(Json& out) {
 if(!out.is_object() || IsPublic(out))return;
 const Json checks=out.value("checks",Json::object());
 const auto check=[&](const char* key,const char* fallback){return checks.contains(key) && checks[key].is_string()?checks[key].get<std::string>():std::string(fallback);};
 const auto sync=check("synchronization","not_run"),memory=check("memory",sync.c_str());
 const auto merged=out.value("result","")=="invalid_lifecycle" || sync=="failed" || memory=="failed"?std::string("failed"):
   sync=="passed"?std::string(memory=="passed"?"passed":"incomplete"):sync;
 if(out.contains("diagnostics") && out["diagnostics"].is_array())
   for(auto& d:out["diagnostics"]) {
     if(!d.is_object())continue;
     const auto internal=d.contains("stage") && d["stage"].is_string()?d["stage"].get<std::string>():std::string("pipeline");
     const auto stage=PublicStage(internal);
     if(stage!=internal) {
       if(!d.contains("details") || !d["details"].is_object())d["details"]=d.contains("details")?Json{{"evidence",std::move(d["details"])}}:Json::object();
       d["details"]["internal_stage"]=internal;
     }
     d["stage"]=stage;
   }
 Json published=Json::object(),evidence=Json::object(),internal=Json::object();
 for(auto it=out.begin();it!=out.end();++it) {
   const auto& key=it.key();
   if(kPublicFields.contains(key) || key.starts_with("_"))published[key]=std::move(it.value());
   else if(kEvidenceFields.contains(key))evidence[key]=std::move(it.value());
   else internal[key]=std::move(it.value());
 }
 published["checks"]={{"synchronization",merged},{"equivalence",check("equivalence","not_requested")}};
 if(!evidence.empty())published["evidence"]=std::move(evidence);
 StripSections(internal);
 if(!internal.empty())published["internal"]=std::move(internal);
 out=std::move(published);
}
inline Json PublicReport(Json report,const std::string& operation=""){Normalize(report,operation);Publish(report);return report;}
}
