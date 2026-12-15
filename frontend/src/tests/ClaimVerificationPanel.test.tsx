import { describe, it, expect, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ClaimVerificationPanel } from '../components/ClaimVerificationPanel';
import type { RAGClaimVerificationSummary } from '../services/assistantService';

describe('ClaimVerificationPanel', () => {
  it('renders legacy notice cleanly when claim_verification is absent', () => {
    render(<ClaimVerificationPanel verification={null} />);
    expect(screen.getByTestId('claim-verification-absent')).toBeInTheDocument();
    expect(screen.getByText(/Semantic verification details were not included/i)).toBeInTheDocument();
  });

  it('renders disabled state clearly without showing a successful summary', () => {
    const verification: RAGClaimVerificationSummary = {
      enabled: false,
      verifier_status: 'disabled',
      is_ready: false,
      model_name: 'cross-encoder/nli-deberta-v3-small',
      verification_latency_ms: 0.2,
      total_claims: 1,
      status_counts: { unverified: 1 },
      claims: [
        {
          claim_id: 'C1',
          claim_text: 'Hybrid retrieval combines dense and sparse search.',
          status: 'unverified',
          max_support_score: 0,
          max_contradiction_score: 0,
          unique_chunk_count: 1,
          unique_document_count: 1,
          total_segments_evaluated: 0,
          explanation: 'Claim verification is disabled in configuration.',
          error_message: 'Claim verification is disabled (ENABLE_CLAIM_VERIFICATION=False).',
        },
      ],
      error_message: 'Claim verification is disabled (ENABLE_CLAIM_VERIFICATION=False).',
    };

    render(<ClaimVerificationPanel verification={verification} />);
    expect(screen.getByText('Verification Disabled')).toBeInTheDocument();
    expect(screen.queryByText('Enabled & Ready')).not.toBeInTheDocument();
    expect(screen.getByText(/Semantic verification is disabled/i)).toBeInTheDocument();
    expect(screen.getByText('Unverified')).toBeInTheDocument();
  });

  it('renders failed/unavailable verifier state with error message', () => {
    const verification: RAGClaimVerificationSummary = {
      enabled: true,
      verifier_status: 'failed',
      is_ready: false,
      model_name: 'cross-encoder/nli-deberta-v3-small',
      verification_latency_ms: 1.4,
      total_claims: 1,
      status_counts: { unverified: 1 },
      claims: [
        {
          claim_id: 'C1',
          claim_text: 'RRF uses k=60.',
          status: 'unverified',
          explanation: 'Service initialization failed.',
          error_message: 'NLI model weights could not be loaded.',
        },
      ],
      error_message: 'NLI model weights could not be loaded.',
    };

    render(<ClaimVerificationPanel verification={verification} />);
    expect(screen.getByText('Verifier Unavailable')).toBeInTheDocument();
    expect(screen.queryByText('Enabled & Ready')).not.toBeInTheDocument();
    expect(screen.getByText(/Semantic verifier unavailable\./i)).toBeInTheDocument();
    expect(screen.getAllByText(/NLI model weights could not be loaded/i).length).toBeGreaterThanOrEqual(1);
  });

  it('renders zero-claim abstention state without claims list', () => {
    const verification: RAGClaimVerificationSummary = {
      enabled: true,
      verifier_status: 'uninitialized',
      is_ready: false,
      verification_latency_ms: 0.1,
      total_claims: 0,
      status_counts: {},
      claims: [],
    };

    render(<ClaimVerificationPanel verification={verification} />);
    expect(screen.getByText('No Claims to Verify')).toBeInTheDocument();
    expect(screen.getByText(/No factual claims were generated in this response/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Inspect Evidence/i })).not.toBeInTheDocument();
  });

  it('renders all six verification statuses with distinct labels and multiple claim outcomes', async () => {
    const user = userEvent.setup();
    const verification: RAGClaimVerificationSummary = {
      enabled: true,
      verifier_status: 'ready',
      is_ready: true,
      model_name: 'cross-encoder/nli-deberta-v3-small',
      model_revision: 'fa2804872c3b4bd748f38c0185cc85775361e735',
      verification_latency_ms: 145.6,
      total_claims: 6,
      status_counts: {
        entailed: 1,
        contradicted: 1,
        conflicting_evidence: 1,
        neutral: 1,
        insufficient_evidence: 1,
        unverified: 1,
      },
      claims: [
        {
          claim_id: 'C1',
          claim_text: 'Claim one is entailed.',
          status: 'entailed',
          max_support_score: 0.942,
          max_contradiction_score: 0.021,
          unique_chunk_count: 1,
          unique_document_count: 1,
          total_segments_evaluated: 1,
          explanation: 'Strong support found.',
        },
        {
          claim_id: 'C2',
          claim_text: 'Claim two is contradicted.',
          status: 'contradicted',
          max_support_score: 0.05,
          max_contradiction_score: 0.91,
          unique_chunk_count: 1,
          unique_document_count: 1,
          total_segments_evaluated: 1,
          explanation: 'Direct contradiction detected.',
        },
        {
          claim_id: 'C3',
          claim_text: 'Claim three has conflicting evidence.',
          status: 'conflicting_evidence',
          max_support_score: 0.85,
          max_contradiction_score: 0.82,
          unique_chunk_count: 2,
          unique_document_count: 2,
          total_segments_evaluated: 3,
          explanation: 'Diverging sources.',
        },
        {
          claim_id: 'C4',
          claim_text: 'Claim four is neutral.',
          status: 'neutral',
          max_support_score: 0.31,
          max_contradiction_score: 0.25,
          unique_chunk_count: 1,
          unique_document_count: 1,
          total_segments_evaluated: 1,
          explanation: 'Inconclusive passage.',
        },
        {
          claim_id: 'C5',
          claim_text: 'Claim five has no evidence.',
          status: 'insufficient_evidence',
          max_support_score: 0,
          max_contradiction_score: 0,
          unique_chunk_count: 0,
          unique_document_count: 0,
          total_segments_evaluated: 0,
          explanation: 'No cited evidence available.',
        },
        {
          claim_id: 'C6',
          claim_text: 'Claim six failed segmentation.',
          status: 'unverified',
          max_support_score: 0,
          max_contradiction_score: 0,
          unique_chunk_count: 1,
          unique_document_count: 1,
          total_segments_evaluated: 0,
          explanation: 'Hypothesis exceeded 70 tokens.',
          error_message: 'Claim hypothesis exceeds reserved budget.',
        },
      ],
    };

    render(<ClaimVerificationPanel verification={verification} />);

    expect(screen.getByText('Partially Verified')).toBeInTheDocument();
    expect(screen.getByText('145.6 ms')).toBeInTheDocument();
    expect(screen.getByText('cross-encoder/nli-deberta-v3-small')).toBeInTheDocument();
    expect(screen.getByText('Entailed: 1')).toBeInTheDocument();
    expect(screen.getByText('Contradicted: 1')).toBeInTheDocument();
    expect(screen.getByText('Conflicting Evidence: 1')).toBeInTheDocument();
    expect(screen.getByText('Neutral: 1')).toBeInTheDocument();
    expect(screen.getByText('Insufficient Evidence: 1')).toBeInTheDocument();
    expect(screen.getByText('Unverified: 1')).toBeInTheDocument();

    // Guardrail disclaimer explicitly clarifies NLI limits
    expect(
      screen.getByText(/Entailed status does not guarantee whole-answer factual truth/i)
    ).toBeInTheDocument();

    // Expand C1 to inspect model disclaimer (not proof of truth)
    const inspectBtns = screen.getAllByRole('button', { name: /Inspect Evidence/i });
    expect(inspectBtns[0]).toHaveAttribute('aria-expanded', 'false');
    await user.click(inspectBtns[0]);
    expect(inspectBtns[0]).toHaveAttribute('aria-expanded', 'true');
    expect(
      screen.getByText(/not independent proof of factual truth/i)
    ).toBeInTheDocument();
  });

  it('expands strongest support & contradiction passages, handles null fields, and expands context divergence', async () => {
    const user = userEvent.setup();
    const onInspectChunk = vi.fn();

    const verification: RAGClaimVerificationSummary = {
      enabled: true,
      verifier_status: 'ready',
      is_ready: true,
      model_name: null,
      verification_latency_ms: null,
      total_claims: 2,
      status_counts: { conflicting_evidence: 1, neutral: 1 },
      claims: [
        {
          claim_id: 'C1',
          claim_text: 'Threshold filtering is enabled by default.',
          status: 'conflicting_evidence',
          max_support_score: 0.91,
          max_contradiction_score: 0.89,
          strongest_support: {
            premise: 'In v1.5 (2024), threshold filtering is enabled by default.',
            entailment_score: 0.91,
            contradiction_score: 0.04,
            neutral_score: 0.05,
            chunk_id: 'chunk-sup-1',
            document_id: 'doc-1',
            filename: 'guide_2024.pdf',
            segment_index: 0,
            total_segments: 2,
            char_start: 10,
            char_end: 65,
            page_start: 3,
            page_end: 4,
          },
          strongest_contradiction: {
            premise: 'In v2.0 (2025), threshold filtering is disabled by default.',
            entailment_score: 0.03,
            contradiction_score: 0.89,
            neutral_score: 0.08,
            chunk_id: 'chunk-con-2',
            document_id: 'doc-2',
            filename: 'release_2025.pdf',
            segment_index: 1,
            total_segments: 2,
            char_start: null,
            char_end: null,
            page_start: null,
            page_end: null,
          },
          unique_chunk_count: 2,
          unique_document_count: 2,
          total_segments_evaluated: 4,
          context_divergence: {
            detected: true,
            differing_categories: ['date', 'version', 'condition'],
            support_markers: { dates: ['2024'], versions: ['1.5'] },
            contradiction_markers: { dates: ['2025'], versions: ['2.0'] },
            differences: {
              date: { support: ['2024'], contradiction: ['2025'] },
              version: { support: ['1.5'], contradiction: ['2.0'] },
              condition: { support: [], contradiction: undefined },
            },
            note: 'Differing contextual markers detected; inspect both cited passages.',
          },
          explanation: 'Conflicting evidence detected.',
        },
        {
          claim_id: 'C2',
          claim_text: 'Claim with null optional scores and missing passages.',
          status: 'neutral',
          max_support_score: null,
          max_contradiction_score: null,
          strongest_support: null,
          strongest_contradiction: null,
          unique_chunk_count: 1,
          unique_document_count: 1,
          total_segments_evaluated: 1,
          explanation: 'Inconclusive.',
        },
      ],
    };

    render(
      <ClaimVerificationPanel
        verification={verification}
        availableChunkIds={new Set(['chunk-sup-1', 'chunk-con-2'])}
        onInspectChunk={onInspectChunk}
      />
    );

    expect(screen.getByText('Enabled & Ready')).toBeInTheDocument();

    // Expand both claims
    const inspectBtns = screen.getAllByRole('button', { name: /Inspect Evidence/i });
    await user.click(inspectBtns[0]);
    await user.click(inspectBtns[1]);

    // Check C1 evidence passages & provenance
    expect(screen.getByText(/In v1\.5 \(2024\), threshold filtering is enabled by default\./i)).toBeInTheDocument();
    expect(screen.getByText('guide_2024.pdf')).toBeInTheDocument();
    expect(screen.getByText('pp. 3–4')).toBeInTheDocument();
    expect(screen.getByText('Segment 1 of 2')).toBeInTheDocument();
    expect(screen.getByText('chars 10–65')).toBeInTheDocument();
    expect(screen.getByText(/In v2\.0 \(2025\), threshold filtering is disabled by default\./i)).toBeInTheDocument();
    expect(screen.getByText('release_2025.pdf')).toBeInTheDocument();

    // Jump to passage button invokes callback with chunk_id
    const jumpButtons = screen.getAllByRole('button', { name: /Jump to Passage/i });
    await user.click(jumpButtons[0]);
    expect(onInspectChunk).toHaveBeenCalledWith('chunk-sup-1');

    // Expand Context Divergence
    const ctxBtn = screen.getByRole('button', { name: /Contextual Differences Detected/i });
    expect(ctxBtn).toHaveAttribute('aria-expanded', 'false');
    await user.click(ctxBtn);
    expect(ctxBtn).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByText('2024')).toBeInTheDocument();
    expect(screen.getByText('2025')).toBeInTheDocument();
    expect(screen.getByText('1.5')).toBeInTheDocument();
    expect(screen.getByText('2.0')).toBeInTheDocument();
    expect(screen.getAllByText('None recorded').length).toBeGreaterThanOrEqual(1);

    // Check C2 empty passage states and N/A score fallback
    expect(screen.getByText(/No supporting passage was recorded for this claim\./i)).toBeInTheDocument();
    expect(screen.getByText(/No contradictory passage was recorded for this claim\./i)).toBeInTheDocument();
    expect(screen.getAllByText('N/A').length).toBeGreaterThanOrEqual(2);
  });
});
