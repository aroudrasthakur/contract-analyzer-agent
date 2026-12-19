export type RunStatus =
  | "IN_PROGRESS"
  | "AWAITING_HUMAN"
  | "COMPLETE"
  | "INCOMPLETE"
  | "FAILED";

export type FindingStatus =
  | "CLEAR"
  | "RISK_IDENTIFIED"
  | "MISSING"
  | "AMBIGUOUS"
  | "NOT_APPLICABLE"
  | "UNVERIFIED";

export type Severity = "NONE" | "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";

export type Verdict =
  | "SUPPORTED"
  | "PARTIALLY_SUPPORTED"
  | "UNSUPPORTED"
  | "AMBIGUOUS";

export type DecisionType =
  | "ACCEPT_INTERPRETATION"
  | "PROVIDE_INTERPRETATION"
  | "LEAVE_UNRESOLVED";

export interface Evidence {
  document_id?: string;
  chunk_id?: string;
  section_id?: string;
  page_number: number;
  exact_quote: string;
  start_offset?: number;
  end_offset?: number;
  citation_match?: string;
}

export interface Finding {
  finding_id: string;
  rule_id: string;
  rule_ids?: string[];
  title: string;
  observation: string;
  status: FindingStatus;
  severity: Severity;
  reasoning: string;
  evidence: Evidence[];
  related_evidence?: Evidence[];
  conflicting_evidence?: Evidence[];
  missing_information?: string[];
  alternative_interpretations?: string[];
  recommended_action?: string;
  affected_parties?: string[];
  consequences?: string;
  verification_status?: Verdict | null;
  human_resolution?: string;
  confidence?: string;
  category?: string;
  finding_source?: "RULEBOOK" | "OPEN_ENDED" | "BOTH" | string;
  materiality?: string;
  related_criterion_ids?: string[];
  revision?: number;
  calculation_records?: Array<{
    operation: string;
    result: string;
    unit?: string;
    currency?: string;
  }>;
}

export interface ReviewRule {
  rule_id: string;
  category: string;
  name: string;
  criteria: string[];
  applicability_guidance?: string;
  requires_evidence?: boolean;
}

export interface RuleAssignment {
  rule_id: string;
  applicable: boolean;
  applicability_reason: string;
}

export interface RuleOutcome {
  rule_id: string;
  classification: FindingStatus;
  finding_ids: string[];
  notes?: string;
}

export interface CriterionCoverageEntry {
  rule_id: string;
  criterion_id: string;
  coverage_state: string;
  proposed_outcome?: string | null;
  applicability?: string | null;
  assessment_status?: string | null;
}

export interface DocumentPage {
  page_number: number;
  extraction_status: "COMPLETE" | "PARTIAL" | "UNREADABLE";
  text: string;
}

export interface AnalysisDocument {
  document_id: string;
  filename: string;
  page_count: number;
  extraction_warnings: string[];
  pages: DocumentPage[];
}

export interface HumanReviewPackage {
  review_item: {
    review_id: string;
    related_finding_ids: string[];
    related_rule_ids: string[];
    issue_type: string;
    title: string;
    explanation: string;
    evidence: Evidence[];
    related_sections: string[];
    alternative_interpretations: string[];
    implications: string;
    recommended_action: string;
  };
  evidence_details: Array<{
    section_id: string;
    page_number: number;
    exact_quote: string;
  }>;
  rule_criteria: Array<{ rule_id: string; name: string; criteria: string[] }>;
  remaining_unavailable_information: string[];
  page_numbers: number[];
  affected_parties: string[];
  question: string;
  severity: Severity;
  interpretations: Array<{
    text: string;
    consequences: string;
    evidence: Evidence[];
  }>;
  additional_information: string[];
}

export interface HumanDecision {
  review_id: string;
  decision_type: DecisionType;
  selected_interpretation: string | null;
  justification: string;
  reviewer: string;
  timestamp: string;
}

export interface AnalysisState {
  analysis_id: string;
  run_status: RunStatus | string | null;
  phase: string | null;
  document: AnalysisDocument | null;
  classification?: {
    primary_type: string;
    secondary_types?: string[];
    confidence: string;
    explanation: string;
  } | null;
  rule_applicability?: Record<string, RuleAssignment> | RuleAssignment[];
  rule_outcomes?: Record<string, RuleOutcome> | RuleOutcome[];
  review_rules?: ReviewRule[];
  criterion_coverage?: Record<string, CriterionCoverageEntry> | CriterionCoverageEntry[];
  open_ended_review_status?: string;
  cache_status?: string;
  findings: Finding[];
  pending_review_items?: HumanReviewPackage[];
  human_review_items?: HumanReviewPackage[];
  human_decisions?: HumanDecision[];
  execution_metrics?: Record<string, unknown> | null;
  final_report?: Record<string, unknown> | null;
  errors?: string[];
  analysis_diagnostics?: {
    reason_codes: string[];
    incomplete_criterion_ids: string[];
    targeted_rounds: number;
  };
  interrupted?: boolean;
  document_available?: boolean;
  upload?: {
    filename?: string;
    size_bytes?: number;
    created_at?: string;
    policy_filename?: string | null;
  };
}

export interface HistoryRow {
  analysis_id: string;
  filename: string | null;
  created_at: string | null;
  updated_at: string | null;
  run_status: string | null;
  overall_analysis_status: string | null;
  material_concerns: number;
  phase: string | null;
}

export interface ActivityEvent {
  timestamp?: string;
  event_type?: string;
  operation?: string;
  iteration?: number;
  status?: string;
  message: string;
}

export interface ReportView {
  report: {
    analysis_id: string;
    filename: string;
    classification: {
      primary_type: string;
      confidence: string;
      explanation: string;
    };
    executive_summary: string;
    financial_findings: Finding[];
    obligations_findings: Finding[];
    legal_risk_findings: Finding[];
    lifecycle_findings: Finding[];
    completeness_findings: Finding[];
    unresolved_findings: Finding[];
    open_ended_findings?: Finding[];
    criterion_coverage?: CriterionCoverageEntry[];
    identified_risk_count?: number;
    unresolved_ambiguity?: boolean;
    incomplete_coverage?: boolean;
    unverified_evidence?: boolean;
    cache_status?: string;
    human_decisions: HumanDecision[];
    extraction_warnings: string[];
    execution_metrics: Record<string, unknown>;
    overall_analysis_status: string;
    rule_coverage: Array<{
      rule_id: string;
      evaluated: boolean;
      finding_ids: string[];
      status_summary: string;
    }>;
  };
  run_status?: string;
  parties?: string[];
  purpose_and_scope?: string;
  extraction_quality?: string[];
  evidence_references?: string[];
  verification_outcomes?: string[];
  company_policy_evaluations?: string[];
  unresolved_material_issues?: string[];
  extra_metrics?: Record<string, unknown>;
  calculations?: string[];
  findings_by_category?: Record<string, Finding[]>;
  risk_detail?: {
    supported_risk_ids: string[];
    partially_supported_risk_ids: string[];
    unsupported_claim_ids: string[];
    unresolved_ambiguity_ids: string[];
    overall_level: string;
  } | null;
}

export interface MetricsPayload {
  analysis_id: string;
  model: string;
  metrics: Record<string, unknown>;
  snapshot?: Record<string, unknown>;
  trace_id: string | null;
  trace_url: string | null;
  tracing_status: string;
  trace_content: boolean;
}

export interface SettingsPayload {
  model: string;
  recursion_limit: number;
  llm_request_timeout_seconds: number;
  tracing: {
    tracing_requested: boolean;
    project: string;
    endpoint: string;
    trace_content: boolean;
    status: string;
  };
}
