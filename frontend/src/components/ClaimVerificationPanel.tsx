import React, { useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileText,
  GitCompare,
  HelpCircle,
  Info,
  MinusCircle,
  Shield,
  ShieldAlert,
  ShieldOff,
  XCircle,
} from 'lucide-react';
import type {
  ClaimContextDivergence,
  RAGClaimVerificationItem,
  RAGClaimVerificationSummary,
  VerifiedEvidencePassage,
} from '../services/assistantService';

interface ClaimVerificationPanelProps {
  verification?: RAGClaimVerificationSummary | null;
  availableChunkIds?: Set<string>;
  onInspectChunk?: (chunkId: string) => void;
}

interface StatusDisplayMeta {
  label: string;
  shortLabel: string;
  modelNote: string;
  badgeClass: string;
  borderClass: string;
  Icon: React.ComponentType<{ className?: string }>;
}

const STATUS_META_MAP: Record<string, StatusDisplayMeta> = {
  entailed: {
    label: 'Entailed (Model-Classified Support)',
    shortLabel: 'Entailed',
    modelNote:
      'The NLI model classified the strongest cited passage as supporting this claim. This indicates model-assessed textual support, not independent proof of factual truth.',
    badgeClass:
      'bg-emerald-100 text-emerald-800 border-emerald-200 dark:bg-emerald-950/70 dark:text-emerald-300 dark:border-emerald-800',
    borderClass: 'border-emerald-200 dark:border-emerald-900/60',
    Icon: CheckCircle2,
  },
  contradicted: {
    label: 'Contradicted (Model-Classified Conflict)',
    shortLabel: 'Contradicted',
    modelNote:
      'The NLI model classified a cited passage as contradicting this claim. This is a model classification signal; inspect the cited passage directly.',
    badgeClass:
      'bg-rose-100 text-rose-800 border-rose-200 dark:bg-rose-950/70 dark:text-rose-300 dark:border-rose-800',
    borderClass: 'border-rose-200 dark:border-rose-900/60',
    Icon: XCircle,
  },
  conflicting_evidence: {
    label: 'Conflicting Evidence',
    shortLabel: 'Conflicting Evidence',
    modelNote:
      'Both supporting and contradicting passages crossed NLI thresholds. Inspect both cited passages and any contextual differences below.',
    badgeClass:
      'bg-amber-100 text-amber-800 border-amber-200 dark:bg-amber-950/70 dark:text-amber-300 dark:border-amber-800',
    borderClass: 'border-amber-200 dark:border-amber-900/60',
    Icon: AlertTriangle,
  },
  neutral: {
    label: 'Neutral / Inconclusive',
    shortLabel: 'Neutral',
    modelNote:
      'Cited passages did not cross either entailment or contradiction NLI thresholds for this claim.',
    badgeClass:
      'bg-slate-100 text-slate-800 border-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700',
    borderClass: 'border-slate-200 dark:border-slate-800',
    Icon: MinusCircle,
  },
  insufficient_evidence: {
    label: 'Insufficient Evidence',
    shortLabel: 'Insufficient Evidence',
    modelNote:
      'No usable cited evidence passages were available to evaluate this claim.',
    badgeClass:
      'bg-yellow-100 text-yellow-800 border-yellow-200 dark:bg-yellow-950/70 dark:text-yellow-300 dark:border-yellow-800',
    borderClass: 'border-yellow-200 dark:border-yellow-900/60',
    Icon: HelpCircle,
  },
  unverified: {
    label: 'Unverified',
    shortLabel: 'Unverified',
    modelNote:
      'Semantic verification did not complete for this claim because verification was disabled, unavailable, or failed.',
    badgeClass:
      'bg-slate-200 text-slate-700 border-slate-300 dark:bg-slate-800/80 dark:text-slate-300 dark:border-slate-700',
    borderClass: 'border-slate-200 dark:border-slate-700',
    Icon: ShieldAlert,
  },
};

const ORDERED_STATUSES = [
  'entailed',
  'contradicted',
  'conflicting_evidence',
  'neutral',
  'insufficient_evidence',
  'unverified',
] as const;

function getStatusMeta(status: string): StatusDisplayMeta {
  const key = (status || 'unverified').toLowerCase();
  return STATUS_META_MAP[key] || STATUS_META_MAP.unverified;
}

function formatScore(value?: number | null): string {
  if (typeof value !== 'number' || Number.isNaN(value)) {
    return 'N/A';
  }
  return value.toFixed(3);
}

function formatPageRange(pageStart?: number | null, pageEnd?: number | null): string | null {
  if (pageStart == null) return null;
  if (pageEnd != null && pageEnd !== pageStart) {
    return `pp. ${pageStart}–${pageEnd}`;
  }
  return `p. ${pageStart}`;
}

function formatCategoryTitle(category: string): string {
  const normalized = category.trim().toLowerCase();
  const labels: Record<string, string> = {
    date: 'Dates',
    dates: 'Dates',
    version: 'Versions',
    versions: 'Versions',
    scope: 'Scopes',
    scopes: 'Scopes',
    condition: 'Conditions',
    conditions: 'Conditions',
  };
  return labels[normalized] || category;
}

function formatMarkerValues(val: unknown): string {
  if (Array.isArray(val)) {
    return val.length > 0 ? val.map((v) => String(v)).join(', ') : 'None recorded';
  }
  if (val == null || val === '') {
    return 'None recorded';
  }
  return String(val);
}

const EvidencePassageCard: React.FC<{
  role: 'supporting' | 'contradictory';
  passage?: VerifiedEvidencePassage | null;
  maxFallbackScore?: number | null;
  availableChunkIds?: Set<string>;
  onInspectChunk?: (chunkId: string) => void;
}> = ({ role, passage, maxFallbackScore, availableChunkIds, onInspectChunk }) => {
  const isSupport = role === 'supporting';
  const heading = isSupport ? 'Strongest Supporting Evidence' : 'Strongest Contradictory Evidence';

  if (!passage) {
    return (
      <div className="p-3 rounded-xl border border-dashed border-slate-200 dark:border-slate-700/80 bg-slate-50/40 dark:bg-slate-800/30 text-xs text-slate-500 dark:text-slate-400">
        <div className="font-semibold text-slate-600 dark:text-slate-300 mb-1">{heading}</div>
        <p>
          {isSupport
            ? 'No supporting passage was recorded for this claim.'
            : 'No contradictory passage was recorded for this claim.'}
        </p>
      </div>
    );
  }

  const pageLabel = formatPageRange(passage.page_start, passage.page_end);
  const rawScore = isSupport ? passage.entailment_score : passage.contradiction_score;
  const displayScore = rawScore ?? maxFallbackScore;
  const canInspectInList =
    Boolean(passage.chunk_id && onInspectChunk) &&
    (!availableChunkIds || availableChunkIds.has(String(passage.chunk_id)));

  return (
    <div
      className={`p-3 rounded-xl border text-xs space-y-2 ${
        isSupport
          ? 'border-emerald-200/80 dark:border-emerald-900/50 bg-emerald-50/40 dark:bg-emerald-950/20'
          : 'border-rose-200/80 dark:border-rose-900/50 bg-rose-50/40 dark:bg-rose-950/20'
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span
          className={`font-semibold ${
            isSupport ? 'text-emerald-800 dark:text-emerald-300' : 'text-rose-800 dark:text-rose-300'
          }`}
        >
          {heading}
        </span>
        <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-white/80 dark:bg-slate-900/70 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300">
          NLI {isSupport ? 'Entailment' : 'Contradiction'} Score: <strong>{formatScore(displayScore)}</strong>
        </span>
      </div>

      <p className="text-slate-700 dark:text-slate-200 leading-relaxed whitespace-pre-wrap break-words font-mono bg-white/70 dark:bg-slate-900/60 p-2.5 rounded-lg border border-slate-200/60 dark:border-slate-800">
        {passage.premise}
      </p>

      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600 dark:text-slate-400">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="inline-flex items-center gap-1 font-medium text-slate-700 dark:text-slate-300">
            <FileText className="w-3 h-3 shrink-0" />
            {passage.filename || 'Source Document'}
          </span>
          {pageLabel && <span>{pageLabel}</span>}
          {typeof passage.segment_index === 'number' && (
            <span>
              Segment {passage.segment_index + 1}
              {typeof passage.total_segments === 'number' && passage.total_segments > 0
                ? ` of ${passage.total_segments}`
                : ''}
            </span>
          )}
          {passage.char_start != null && passage.char_end != null && (
            <span className="font-mono">
              chars {passage.char_start}–{passage.char_end}
            </span>
          )}
        </div>

        {canInspectInList && passage.chunk_id && onInspectChunk && (
          <button
            type="button"
            onClick={() => onInspectChunk(String(passage.chunk_id))}
            className="text-indigo-600 dark:text-indigo-400 hover:underline font-medium"
          >
            Jump to Passage
          </button>
        )}
      </div>
    </div>
  );
};

const ContextDivergenceSection: React.FC<{
  divergence: ClaimContextDivergence;
  claimKey: string;
}> = ({ divergence, claimKey }) => {
  const [expanded, setExpanded] = useState(false);
  const categories = Array.isArray(divergence.differing_categories)
    ? divergence.differing_categories
    : [];
  const differences =
    divergence.differences && typeof divergence.differences === 'object'
      ? divergence.differences
      : {};

  if (!divergence.detected && categories.length === 0) {
    return null;
  }

  const panelId = `context-divergence-${claimKey}`;

  return (
    <div className="rounded-xl border border-amber-200 dark:border-amber-900/60 bg-amber-50/50 dark:bg-amber-950/20 text-xs">
      <button
        type="button"
        aria-expanded={expanded}
        aria-controls={panelId}
        onClick={() => setExpanded((prev) => !prev)}
        className="w-full px-3 py-2 flex items-center justify-between gap-2 text-left hover:bg-amber-100/40 dark:hover:bg-amber-900/20 rounded-xl transition focus:outline-none focus:ring-2 focus:ring-amber-500/40"
      >
        <div className="flex flex-wrap items-center gap-2">
          <GitCompare className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400 shrink-0" />
          <span className="font-semibold text-amber-900 dark:text-amber-200">
            Contextual Differences Detected
          </span>
          {categories.map((cat) => (
            <span
              key={cat}
              className="px-2 py-0.5 rounded-md bg-amber-100 dark:bg-amber-900/60 text-amber-800 dark:text-amber-200 font-medium text-[11px]"
            >
              {formatCategoryTitle(cat)}
            </span>
          ))}
        </div>
        <span className="inline-flex items-center gap-1 text-[11px] font-medium text-amber-700 dark:text-amber-300 shrink-0">
          {expanded ? 'Hide Context' : 'Inspect Context'}
          {expanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </span>
      </button>

      {expanded && (
        <div
          id={panelId}
          className="px-3 pb-3 pt-2 border-t border-amber-200/70 dark:border-amber-900/50 space-y-2.5"
        >
          <p className="text-amber-900 dark:text-amber-200 leading-relaxed">
            {divergence.note ||
              'Contextual markers (dates, versions, scopes, or conditions) differ between the supporting and contradicting passages. These differences may explain why evidence diverges, but do not automatically resolve the conflict.'}
          </p>

          {categories.length > 0 && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {categories.map((cat) => {
                const diffEntry = differences[cat] as
                  | { support?: unknown; contradiction?: unknown }
                  | undefined;
                const supVal = diffEntry?.support;
                const conVal = diffEntry?.contradiction;
                return (
                  <div
                    key={cat}
                    className="p-2.5 rounded-lg bg-white/80 dark:bg-slate-900/70 border border-amber-200/70 dark:border-amber-900/50 space-y-1"
                  >
                    <div className="font-semibold text-slate-800 dark:text-slate-200">
                      {formatCategoryTitle(cat)}
                    </div>
                    <div className="text-[11px] text-slate-600 dark:text-slate-400">
                      <span className="font-medium text-emerald-700 dark:text-emerald-400">Supporting:</span>{' '}
                      <span className="font-mono">{formatMarkerValues(supVal)}</span>
                    </div>
                    <div className="text-[11px] text-slate-600 dark:text-slate-400">
                      <span className="font-medium text-rose-700 dark:text-rose-400">Contradicting:</span>{' '}
                      <span className="font-mono">{formatMarkerValues(conVal)}</span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

const ClaimVerificationCard: React.FC<{
  claim: RAGClaimVerificationItem;
  index: number;
  availableChunkIds?: Set<string>;
  onInspectChunk?: (chunkId: string) => void;
}> = ({ claim, index, availableChunkIds, onInspectChunk }) => {
  const [expanded, setExpanded] = useState(false);
  const meta = getStatusMeta(claim.status);
  const { Icon } = meta;
  const claimId = claim.claim_id || `C${index + 1}`;
  const panelId = `claim-verification-panel-${claimId}-${index}`;

  const chunkCount = claim.unique_chunk_count ?? claim.unique_chunk_ids?.length ?? 0;
  const docCount = claim.unique_document_count ?? claim.unique_document_ids?.length ?? 0;
  const segCount = claim.total_segments_evaluated ?? 0;

  return (
    <div
      className={`rounded-xl border bg-slate-50/50 dark:bg-slate-800/30 transition ${meta.borderClass}`}
    >
      <div className="p-3.5 space-y-2.5">
        <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-2.5">
          <div className="space-y-1 min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="px-2 py-0.5 rounded bg-slate-200/80 dark:bg-slate-700 text-slate-800 dark:text-slate-200 font-mono text-[11px] font-bold">
                {claimId}
              </span>
              <span
                className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full border text-[11px] font-semibold ${meta.badgeClass}`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span>{meta.shortLabel}</span>
              </span>
            </div>
            <p className="text-xs sm:text-sm text-slate-800 dark:text-slate-200 leading-relaxed break-words">
              {claim.claim_text}
            </p>
          </div>

          <button
            type="button"
            aria-expanded={expanded}
            aria-controls={panelId}
            onClick={() => setExpanded((prev) => !prev)}
            className="inline-flex items-center gap-1 self-start shrink-0 px-2.5 py-1 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-[11px] font-semibold text-indigo-600 dark:text-indigo-400 hover:bg-slate-50 dark:hover:bg-slate-800 transition focus:outline-none focus:ring-2 focus:ring-indigo-500/30"
          >
            {expanded ? 'Hide Evidence' : 'Inspect Evidence'}
            {expanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        </div>

        {/* Compact Metrics & Provenance Counts */}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-slate-500 dark:text-slate-400">
          <span>
            Max Support NLI Score:{' '}
            <strong className="font-mono text-slate-700 dark:text-slate-300">
              {formatScore(claim.max_support_score)}
            </strong>
          </span>
          <span>
            Max Contradiction NLI Score:{' '}
            <strong className="font-mono text-slate-700 dark:text-slate-300">
              {formatScore(claim.max_contradiction_score)}
            </strong>
          </span>
          <span>
            Provenance:{' '}
            <strong className="text-slate-700 dark:text-slate-300">
              {chunkCount} {chunkCount === 1 ? 'chunk' : 'chunks'}
            </strong>{' '}
            ·{' '}
            <strong className="text-slate-700 dark:text-slate-300">
              {docCount} {docCount === 1 ? 'document' : 'documents'}
            </strong>{' '}
            ·{' '}
            <strong className="text-slate-700 dark:text-slate-300">
              {segCount} {segCount === 1 ? 'segment' : 'segments'}
            </strong>
          </span>
        </div>

        {claim.error_message && (
          <div className="p-2.5 rounded-lg border border-rose-200 dark:border-rose-900/60 bg-rose-50/70 dark:bg-rose-950/30 text-[11px] text-rose-800 dark:text-rose-300 flex items-start gap-2">
            <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
            <span>{claim.error_message}</span>
          </div>
        )}
      </div>

      {expanded && (
        <div
          id={panelId}
          className="px-3.5 pb-3.5 pt-3 border-t border-slate-200/80 dark:border-slate-700/70 space-y-3 bg-white/60 dark:bg-slate-900/40 rounded-b-xl"
        >
          {/* Status Classification Explanation */}
          <div className="text-xs space-y-1.5">
            <div className="font-semibold text-slate-700 dark:text-slate-200">
              Classification: {meta.label}
            </div>
            <p className="text-slate-600 dark:text-slate-400 leading-relaxed">{meta.modelNote}</p>
            {claim.explanation && (
              <p className="text-[11px] text-slate-500 dark:text-slate-400 bg-slate-100/70 dark:bg-slate-800/70 p-2 rounded-lg">
                <strong className="text-slate-700 dark:text-slate-300">Verifier Detail:</strong>{' '}
                {claim.explanation}
              </p>
            )}
          </div>

          {/* Strongest Support & Contradiction Evidence Passages */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <EvidencePassageCard
              role="supporting"
              passage={claim.strongest_support}
              maxFallbackScore={claim.max_support_score}
              availableChunkIds={availableChunkIds}
              onInspectChunk={onInspectChunk}
            />
            <EvidencePassageCard
              role="contradictory"
              passage={claim.strongest_contradiction}
              maxFallbackScore={claim.max_contradiction_score}
              availableChunkIds={availableChunkIds}
              onInspectChunk={onInspectChunk}
            />
          </div>

          {/* Context Divergence */}
          {claim.context_divergence && (
            <ContextDivergenceSection
              divergence={claim.context_divergence}
              claimKey={`${claimId}-${index}`}
            />
          )}
        </div>
      )}
    </div>
  );
};

export const ClaimVerificationPanel: React.FC<ClaimVerificationPanelProps> = ({
  verification,
  availableChunkIds,
  onInspectChunk,
}) => {
  // State 5: Verification section absent (older Phase 5 response)
  if (!verification) {
    return (
      <div
        data-testid="claim-verification-absent"
        className="p-4 rounded-2xl border border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-900/60 text-xs text-slate-500 dark:text-slate-400 flex items-center gap-2.5"
      >
        <Info className="w-4 h-4 text-slate-400 shrink-0" />
        <span>
          Semantic verification details were not included in this response (legacy Phase 5 response format).
        </span>
      </div>
    );
  }

  const claims = Array.isArray(verification.claims) ? verification.claims : [];
  const statusCounts =
    verification.status_counts && typeof verification.status_counts === 'object'
      ? verification.status_counts
      : {};

  const isDisabled = !verification.enabled || verification.verifier_status === 'disabled';
  const isFailed =
    !isDisabled &&
    (verification.verifier_status === 'failed' ||
      (verification.total_claims > 0 && !verification.is_ready && Boolean(verification.error_message)));
  const isNoClaims = !isDisabled && !isFailed && verification.total_claims === 0 && claims.length === 0;
  const hasPartialFailure =
    !isDisabled &&
    !isFailed &&
    !isNoClaims &&
    (Boolean(verification.error_message) || (statusCounts.unverified ?? 0) > 0);

  let headerTitle = 'Claim-Level Semantic Verification';
  let statusPillLabel = 'Enabled & Ready';
  let statusPillClass =
    'bg-emerald-100 text-emerald-800 dark:bg-emerald-950/70 dark:text-emerald-300';
  let HeaderIcon = Shield;

  if (isDisabled) {
    statusPillLabel = 'Verification Disabled';
    statusPillClass = 'bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-300';
    HeaderIcon = ShieldOff;
  } else if (isFailed) {
    statusPillLabel = 'Verifier Unavailable';
    statusPillClass = 'bg-rose-100 text-rose-800 dark:bg-rose-950/70 dark:text-rose-300';
    HeaderIcon = ShieldAlert;
  } else if (isNoClaims) {
    statusPillLabel = 'No Claims to Verify';
    statusPillClass = 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300';
    HeaderIcon = Shield;
  } else if (hasPartialFailure) {
    statusPillLabel = 'Partially Verified';
    statusPillClass = 'bg-amber-100 text-amber-800 dark:bg-amber-950/70 dark:text-amber-300';
    HeaderIcon = AlertTriangle;
  }

  return (
    <section
      aria-label="Claim-Level Semantic Verification"
      className="p-6 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-sm space-y-4"
    >
      {/* Verification Summary Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-100 dark:border-slate-800">
        <div className="flex flex-wrap items-center gap-2">
          <HeaderIcon className="w-4 h-4 text-indigo-500 shrink-0" />
          <h3 className="text-sm font-bold text-slate-900 dark:text-slate-100">{headerTitle}</h3>
          <span className={`px-2.5 py-0.5 rounded-full text-[11px] font-semibold ${statusPillClass}`}>
            {statusPillLabel}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
          <span>
            Claims Evaluated: <strong>{verification.total_claims}</strong>
          </span>
          {typeof verification.verification_latency_ms === 'number' && (
            <>
              <span className="text-slate-300 dark:text-slate-700">•</span>
              <span className="font-mono">{verification.verification_latency_ms} ms</span>
            </>
          )}
          {verification.model_name && (
            <>
              <span className="text-slate-300 dark:text-slate-700">•</span>
              <span className="font-mono text-[11px]">{verification.model_name}</span>
            </>
          )}
        </div>
      </div>

      {/* Distinct Non-Success / Informational Banners */}
      {isDisabled && (
        <div className="p-3 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/50 text-xs text-slate-600 dark:text-slate-300 flex items-start gap-2">
          <ShieldOff className="w-4 h-4 text-slate-500 shrink-0 mt-0.5" />
          <div>
            <strong>Semantic verification is disabled.</strong>{' '}
            {verification.error_message || 'Claim-level NLI checking is turned off in backend configuration.'}
          </div>
        </div>
      )}

      {isFailed && (
        <div className="p-3 rounded-xl border border-rose-200 dark:border-rose-900/60 bg-rose-50 dark:bg-rose-950/30 text-xs text-rose-800 dark:text-rose-300 flex items-start gap-2">
          <ShieldAlert className="w-4 h-4 text-rose-500 shrink-0 mt-0.5" />
          <div>
            <strong>Semantic verifier unavailable.</strong>{' '}
            {verification.error_message || 'The NLI verifier model failed to initialize or execute.'}
          </div>
        </div>
      )}

      {!isDisabled && !isFailed && verification.error_message && (
        <div className="p-3 rounded-xl border border-amber-200 dark:border-amber-900/60 bg-amber-50 dark:bg-amber-950/30 text-xs text-amber-800 dark:text-amber-300 flex items-start gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
          <div>
            <strong>Verification warning:</strong> {verification.error_message}
          </div>
        </div>
      )}

      {isNoClaims && (
        <div className="p-3 rounded-xl border border-dashed border-slate-200 dark:border-slate-700 text-xs text-slate-500 dark:text-slate-400">
          No factual claims were generated in this response for semantic verification.
        </div>
      )}

      {/* Status Distribution Chips & Interpretation Guardrail */}
      {!isNoClaims && (
        <div className="space-y-2">
          {Object.keys(statusCounts).length > 0 && (
            <div className="flex flex-wrap items-center gap-2">
              {ORDERED_STATUSES.filter((st) => (statusCounts[st] ?? 0) > 0).map((st) => {
                const meta = getStatusMeta(st);
                const { Icon } = meta;
                return (
                  <span
                    key={st}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs font-semibold ${meta.badgeClass}`}
                  >
                    <Icon className="w-3.5 h-3.5 shrink-0" />
                    <span>
                      {meta.shortLabel}: {statusCounts[st]}
                    </span>
                  </span>
                );
              })}
              {Object.keys(statusCounts)
                .filter((st) => !(ORDERED_STATUSES as readonly string[]).includes(st) && statusCounts[st] > 0)
                .map((st) => (
                  <span
                    key={st}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs font-semibold bg-slate-100 text-slate-700 border-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700"
                  >
                    {st}: {statusCounts[st]}
                  </span>
                ))}
            </div>
          )}

          {!isDisabled && !isFailed && claims.length > 0 && (
            <p className="text-[11px] text-slate-400 dark:text-slate-500">
              Semantic verification evaluates each individual claim against its cited passages using an NLI model. Raw NLI scores are not calibrated probabilities, and Entailed status does not guarantee whole-answer factual truth.
            </p>
          )}
        </div>
      )}

      {/* Per-Claim Verification Cards */}
      {claims.length > 0 && (
        <div className="space-y-2.5">
          {claims.map((claim, idx) => (
            <ClaimVerificationCard
              key={`${claim.claim_id || 'claim'}-${idx}`}
              claim={claim}
              index={idx}
              availableChunkIds={availableChunkIds}
              onInspectChunk={onInspectChunk}
            />
          ))}
        </div>
      )}
    </section>
  );
};
