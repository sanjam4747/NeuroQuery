import { apiClient } from './api';
import type { RetrievalMetadata } from './retrievalService';

export interface RAGCitationItem {
  source_id: string;
  chunk_id: string;
  document_id: string;
  filename: string;
  page_start?: number | null;
  page_end?: number | null;
  text_snippet: string;
  dense_score?: number | null;
  bm25_score?: number | null;
  rrf_score: number;
  reranker_score?: number | null;
  final_rank: number;
}

export interface RAGClaimItem {
  claim_text: string;
  citation_ids: string[];
  citations: RAGCitationItem[];
  is_supported?: boolean;
  unsupported_citation_ids?: string[];
}

export interface RAGGenerationMetadata {
  provider: string;
  model: string;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  total_tokens?: number | null;
  generation_latency_ms: number;
}

export type VerificationStatus =
  | 'entailed'
  | 'contradicted'
  | 'conflicting_evidence'
  | 'neutral'
  | 'insufficient_evidence'
  | 'unverified';

export type NLIServiceStatus =
  | 'uninitialized'
  | 'ready'
  | 'failed'
  | 'disabled';

export interface VerifiedEvidencePassage {
  premise: string;
  entailment_score: number;
  contradiction_score: number;
  neutral_score: number;
  chunk_id?: string | null;
  document_id?: string | null;
  filename?: string | null;
  segment_index?: number;
  total_segments?: number;
  char_start?: number | null;
  char_end?: number | null;
  page_start?: number | null;
  page_end?: number | null;
  metadata_json?: Record<string, unknown> | null;
}

export interface ClaimContextDivergence {
  detected: boolean;
  differing_categories: string[];
  support_markers: Record<string, unknown>;
  contradiction_markers: Record<string, unknown>;
  differences: Record<string, unknown>;
  note?: string | null;
}

export interface RAGClaimVerificationItem {
  claim_id?: string | null;
  claim_text: string;
  status: VerificationStatus | string;
  max_support_score?: number | null;
  max_contradiction_score?: number | null;
  strongest_support?: VerifiedEvidencePassage | null;
  strongest_contradiction?: VerifiedEvidencePassage | null;
  unique_chunk_ids?: string[];
  unique_document_ids?: string[];
  unique_chunk_count?: number;
  unique_document_count?: number;
  total_segments_evaluated?: number;
  context_divergence?: ClaimContextDivergence | null;
  explanation?: string;
  error_message?: string | null;
}

export interface RAGClaimVerificationSummary {
  enabled: boolean;
  verifier_status: NLIServiceStatus | string;
  is_ready: boolean;
  model_name?: string | null;
  model_revision?: string | null;
  verification_latency_ms?: number | null;
  total_claims: number;
  status_counts: Record<string, number>;
  claims: RAGClaimVerificationItem[];
  error_message?: string | null;
}

export interface RAGDiagnostics {
  query_validation_ms: number;
  retrieval_latency_ms: number;
  context_building_ms: number;
  inference_latency_ms: number;
  citation_validation_ms: number;
  claim_verification_ms?: number | null;
  total_latency_ms: number;
  evidence_chunks_retrieved: number;
  evidence_chunks_selected: number;
  context_tokens_used: number;
}

export interface RAGQueryRequest {
  question: string;
  document_ids?: string[] | null;
  top_k?: number;
  enable_reranking?: boolean;
  similarity_threshold?: number | null;
  temperature?: number | null;
  max_output_tokens?: number | null;
}

export interface RAGQueryResponse {
  question: string;
  answer: string;
  is_answered: boolean;
  claims: RAGClaimItem[];
  citations: RAGCitationItem[];
  evidence_sources: RAGCitationItem[];
  insufficient_evidence_reason?: string | null;
  invalid_citation_ids: string[];
  parsing_status?: string;
  retrieval_metadata: RetrievalMetadata;
  generation_metadata: RAGGenerationMetadata;
  diagnostics: RAGDiagnostics;
  claim_verification?: RAGClaimVerificationSummary | null;
}

export interface RAGHealthResponse {
  status: 'healthy' | 'degraded' | 'unavailable';
  provider: string;
  model: string;
  provider_available: boolean;
  latency_ms?: number | null;
  details: Record<string, unknown>;
  error_message?: string | null;
}

export const assistantService = {
  async ask(request: RAGQueryRequest): Promise<RAGQueryResponse> {
    const response = await apiClient.post<RAGQueryResponse>('/assistant/ask', request);
    return response.data;
  },

  async getHealth(): Promise<RAGHealthResponse> {
    const response = await apiClient.get<RAGHealthResponse>('/assistant/health');
    return response.data;
  },
};
