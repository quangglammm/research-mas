export type ExecutionMode = "single" | "agentic";
export type RunModeInput = "auto" | "single" | "agentic";
export type HITLGateType =
  | "plan_approval"
  | "round_escalation"
  | "budget_threshold"
  | "high_risk_tool"
  | "guardrail_escalation"
  | "low_citation";
export type HITLDecisionType = "approve" | "reject" | "modify" | "synthesize_now";

export interface TokenUsage {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  cost_usd: number;
}

export interface PlanStep {
  id: string;
  task: string;
  status: "pending" | "in_progress" | "done";
  notes: string;
}

export interface SourceDocument {
  source_id: string;
  url: string;
  title: string;
  snippet: string;
  extracted_text: string;
  retrieved_by: string;
}

export interface ExtractedClaim {
  claim: string;
  evidence: string;
  source_urls: string[];
  confidence: number;
}

export interface SubagentBrief {
  brief_id: string;
  objective: string;
  focus_questions: string[];
  suggested_queries: string[];
  max_steps: number;
  allowed_tools?: string[] | null;
}

export interface SubagentFindings {
  brief_id: string;
  objective: string;
  summary: string;
  claims: ExtractedClaim[];
  sources: SourceDocument[];
  open_questions: string[];
  status: "ok" | "partial" | "failed" | "budget_stopped";
  error?: string | null;
}

export interface AssessmentResult {
  sufficient: boolean;
  coverage_score: number;
  gaps: string[];
  next_focus: string[];
  rationale: string;
}

export interface RoundState {
  round_idx: number;
  briefs: SubagentBrief[];
  findings: SubagentFindings[];
  assessment?: AssessmentResult | null;
}

export interface CitationItem {
  citation_number: number;
  source_id: string;
  url: string;
  title: string;
  supporting_excerpt: string;
}

export interface ClaimVerification {
  claim: string;
  citation_numbers: number[];
  source_ids: string[];
  status: "supported" | "partially_supported" | "unsupported";
  note: string;
}

export interface FinalReport {
  run_id: string;
  query: string;
  mode: ExecutionMode;
  title: string;
  markdown: string;
  citations: CitationItem[];
  claim_checks: ClaimVerification[];
  unsupported_claims: string[];
  citation_coverage: number;
  sources: SourceDocument[];
  usage: TokenUsage;
  latency_ms: number;
  status: string;
  error?: string | null;
}

export interface InterruptRequest {
  interrupt_id: string;
  gate: HITLGateType;
  stage: string;
  summary: string;
  payload: Record<string, unknown>;
  created_at: string;
}

export interface KnowledgeEntry {
  entry_id: string;
  run_id: string;
  query: string;
  claim: string;
  evidence: string;
  source_url: string;
  source_title: string;
  confidence: number;
  created_at: string;
}

export interface RunState {
  run_id: string;
  query: string;
  mode_override?: ExecutionMode | null;
  stage: string;
  classification?: {
    complexity: string;
    mode: ExecutionMode;
    reasoning: string;
    estimated_subtasks: number;
    source: string;
  } | null;
  recalled_knowledge: KnowledgeEntry[];
  plan?: {
    goal: string;
    strategy: string;
    subtasks: SubagentBrief[];
    done_criteria: string[];
  } | null;
  rounds: RoundState[];
  single_agent_findings?: SubagentFindings | null;
  loaded_skills: string[];
  agent_plan: PlanStep[];
  scratchpad: Record<string, string>;
  single_agent_history: string[];
  sources: Record<string, SourceDocument>;
  report?: FinalReport | null;
  usage: TokenUsage;
  subagents_spawned: number;
  pending_interrupt?: InterruptRequest | null;
  human_feedback: string[];
  started_at: string;
  updated_at: string;
  error?: string | null;
}

export interface TraceEvent {
  event_id: string;
  run_id: string;
  timestamp: string;
  event_type: string;
  span_id?: string | null;
  parent_span_id?: string | null;
  component: string;
  step_name: string;
  agent_id: string;
  round_idx?: number | null;
  model?: string | null;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  cost_usd: number;
  latency_ms: number;
  status: string;
  cache_hit?: boolean | null;
  error_type?: string | null;
  metadata: Record<string, unknown>;
}

export interface TraceSummary {
  run_id: string;
  total_events: number;
  total_llm_calls: number;
  total_tool_calls: number;
  cache_hits: number;
  cache_hit_rate: number;
  usage: TokenUsage;
  total_latency_ms: number;
  by_component: Record<string, Record<string, number>>;
  errors: string[];
}

export interface FailureRecord {
  category: string;
  severity: "low" | "medium" | "high";
  message: string;
  evidence: Record<string, unknown>;
}

export interface RunListItem {
  run_id: string;
  query: string;
  stage: string;
  mode?: string | null;
  active: boolean;
  updated_at: string;
  total_tokens: number;
  cost_usd: number;
  citation_coverage?: number | null;
}

export interface RunDetailResponse {
  state: RunState;
  active: boolean;
  events: TraceEvent[];
  trace_summary: TraceSummary;
  failures: FailureRecord[];
  pending_interrupts: InterruptRequest[];
}

export interface SkillInfo {
  name: string;
  description: string;
  instructions: string;
  tags: string[];
  path: string;
}

export interface ToolInfo {
  name: string;
  description: string;
  risk_level: string;
  cacheable: boolean;
  args_schema: Record<string, unknown>;
  assigned_roles: string[];
}

export interface ToolsCatalogResponse {
  tools: ToolInfo[];
  policies: Record<string, string[]>;
}

export interface EvalListItem {
  eval_id: string;
  created_at: string;
  arms: string[];
  case_count: number;
  arm_summaries: Record<string, Record<string, number | string | null>>;
  failure_counts: Record<string, number>;
}
