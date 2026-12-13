import { Music } from 'lucide-react';

interface MusicalNotesDisplayProps {
  isVisible: boolean;
  alternatingSlots?: AlternatingOnOffSlotsPayload | null;
}

interface AlternatingSlotStringCandidatePayload {
  string_id?: number;
  count?: number;
  confidence_sum?: number;
  max_confidence?: number;
}

interface AlternatingSlotEntryPayload {
  beat_index?: number;
  beat_time_sec?: number;
  strings?: number[];
  left_hand_involved?: boolean;
  left_hand_note?: string;
  left_hand_touch_count_near_slot?: number;
  string_candidates?: AlternatingSlotStringCandidatePayload[];
}

interface AlternatingOnOffSlotsPayload {
  format?: string;
  slot_start?: string;
  sequence_length?: number;
  sequence?: Array<Record<string, AlternatingSlotEntryPayload>>;
}

interface AlternatingSlotCell {
  kind: 'on_beat' | 'off_beat';
  data: AlternatingSlotEntryPayload;
}

interface AlternatingPairCell {
  onBeat: AlternatingSlotEntryPayload | null;
  offBeat: AlternatingSlotEntryPayload | null;
}

const getQuadrantStrings = (slot: AlternatingSlotEntryPayload | null) => {
  const strings = Array.isArray(slot?.strings)
    ? slot!.strings.filter((value): value is number => typeof value === 'number' && Number.isFinite(value))
    : [];
  const primary = strings[0] ?? 0;
  const secondary = strings[1] ?? null;
  return {
    primary,
    secondary,
    showPrimaryDot: Boolean(slot?.left_hand_involved),
    showSecondaryDot: Boolean(slot?.left_hand_involved && secondary !== null),
  };
};

const buildAlternatingPairs = (payload: AlternatingOnOffSlotsPayload | null | undefined): AlternatingPairCell[] => {
  const seq = Array.isArray(payload?.sequence) ? payload!.sequence : [];
  const normalized: AlternatingSlotCell[] = [];
  seq.forEach((row) => {
    if (!row || typeof row !== 'object') return;
    if ('on_beat' in row && row.on_beat && typeof row.on_beat === 'object') {
      normalized.push({ kind: 'on_beat', data: row.on_beat as AlternatingSlotEntryPayload });
      return;
    }
    if ('off_beat' in row && row.off_beat && typeof row.off_beat === 'object') {
      normalized.push({ kind: 'off_beat', data: row.off_beat as AlternatingSlotEntryPayload });
    }
  });

  if (normalized.length === 0) {
    return [];
  }

  const pairs: AlternatingPairCell[] = [];
  let current: AlternatingPairCell = { onBeat: null, offBeat: null };
  normalized.forEach((slot) => {
    if (slot.kind === 'on_beat') {
      if (current.onBeat !== null || current.offBeat !== null) {
        pairs.push(current);
        current = { onBeat: null, offBeat: null };
      }
      current.onBeat = slot.data;
      return;
    }
    if (current.offBeat !== null) {
      pairs.push(current);
      current = { onBeat: null, offBeat: null };
    }
    current.offBeat = slot.data;
  });
  if (current.onBeat !== null || current.offBeat !== null) {
    pairs.push(current);
  }
  return pairs;
};

const StringMark = ({ value, dotted }: { value: number | null; dotted: boolean }) => {
  if (value === null) return null;
  return (
    <span className="inline-flex items-center gap-1 font-heading text-base font-bold leading-none">
      <span>{value}</span>
      {dotted && value !== 0 ? (
        <span className="h-1.5 w-1.5 rounded-full bg-cyan-300 shadow-[0_0_8px_rgba(103,232,249,0.6)]" />
      ) : null}
    </span>
  );
};

const MusicalNotesDisplay = ({ isVisible, alternatingSlots }: MusicalNotesDisplayProps) => {
  const notePairs = buildAlternatingPairs(alternatingSlots);
  if (!isVisible) return null;

  return (
    <div className="w-full max-w-6xl mx-auto animate-fade-in">
      {/* Generated Notes */}
      <div className="glass-strong relative overflow-hidden rounded-2xl p-4 sm:p-5">
        <div className="mb-6 flex items-center gap-3">
          <div className="flex items-center gap-3">
            <div
              className="w-10 h-10 rounded-xl flex items-center justify-center"
              style={{
                background: 'hsl(var(--gold) / 0.2)',
              }}
            >
              <Music className="w-5 h-5 text-gold" />
            </div>
            <div>
              <h3 className="font-heading text-lg font-bold">Generated Notes</h3>
              <p className="text-xs text-muted-foreground">Musical notation sequence</p>
            </div>
          </div>
        </div>

        {notePairs.length > 0 ? (
          <>
            <div
              aria-label="Generated Notes is a work in progress"
              className="pointer-events-none absolute left-1/2 top-[58%] z-20 w-[calc(100%-1rem)] -translate-x-1/2 -translate-y-1/2 rotate-[-16deg] select-none text-center"
            >
              <span className="inline-block max-w-full border-4 border-yellow-300/30 bg-yellow-300/[0.04] px-6 py-3 text-4xl font-bold uppercase text-yellow-300/20 sm:px-10 sm:py-4 sm:text-7xl lg:text-8xl">
                Work in progress
              </span>
            </div>
            <div className="mb-3 flex items-center justify-between gap-3 text-xs text-muted-foreground">
              <span>Each card = one on/off beat pair</span>
              <span>Dot on number = left hand involved in that slot</span>
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 md:grid-cols-4 xl:grid-cols-6 2xl:grid-cols-8">
              {notePairs.map((pair, i) => {
                const on = getQuadrantStrings(pair.onBeat);
                const off = getQuadrantStrings(pair.offBeat);
                const onBeatIndex = typeof pair.onBeat?.beat_index === 'number' ? pair.onBeat.beat_index : null;
                const offBeatIndex = typeof pair.offBeat?.beat_index === 'number' ? pair.offBeat.beat_index : null;
                const label = onBeatIndex !== null || offBeatIndex !== null
                  ? `${onBeatIndex !== null ? onBeatIndex : '-'} / ${offBeatIndex !== null ? offBeatIndex : '-'}`
                  : `Pair ${i + 1}`;
                return (
                  <div
                    key={`pair-${i}-${onBeatIndex ?? 'x'}-${offBeatIndex ?? 'y'}`}
                    className="relative glass rounded-xl p-3"
                  >
                    <div className="mb-2 flex items-center justify-between text-[11px] text-muted-foreground">
                      <span>Pair {i + 1}</span>
                      <span>{label}</span>
                    </div>

                    <div className="relative h-28 rounded-lg border border-border/30 bg-black/10">
                      <div className="absolute left-1/2 top-1 bottom-1 border-l border-dashed border-white/20" />
                      <div className="absolute top-1/2 left-1 right-1 border-t border-dashed border-white/20" />

                      <div className="absolute left-2 top-2 flex items-center">
                        <StringMark value={on.primary} dotted={on.showPrimaryDot} />
                      </div>
                      <div className="absolute left-2 bottom-2 flex items-center">
                        <StringMark value={on.secondary} dotted={on.showSecondaryDot} />
                      </div>
                      <div className="absolute right-2 top-2 flex items-center justify-end">
                        <StringMark value={off.secondary} dotted={Boolean(pair.offBeat?.left_hand_involved && off.secondary !== null)} />
                      </div>
                      <div className="absolute right-2 bottom-2 flex items-center justify-end">
                        <StringMark value={off.primary} dotted={Boolean(pair.offBeat?.left_hand_involved)} />
                      </div>

                      <div className="pointer-events-none absolute inset-x-0 top-1/2 -translate-y-1/2 text-center text-[10px] text-white/30">
                        on | off
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="mt-4 border-t border-border/30 pt-3 text-[11px] text-muted-foreground">
              TL=On1, BL=On2, BR=Off1, TR=Off2
            </div>
          </>
        ) : (
          <div className="rounded-xl border border-border/40 bg-background/20 p-4 text-sm text-muted-foreground">
            No beat-aligned notes were detected for this video.
          </div>
        )}
      </div>
    </div>
  );
};

export default MusicalNotesDisplay;
