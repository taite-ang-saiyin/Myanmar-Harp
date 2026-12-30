interface MusicalNotesDisplayProps {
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
        <span className="size-1.5 rounded-full bg-amber-800"><span className="sr-only">Left hand</span></span>
      ) : null}
    </span>
  );
};

const MusicalNotesDisplay = ({ alternatingSlots }: MusicalNotesDisplayProps) => {
  const notePairs = buildAlternatingPairs(alternatingSlots);

  return (
    <section data-reveal="" className="glass-strong rounded-[1.75rem] p-4 sm:p-6">
      <h2 className="mb-3 font-display text-3xl font-medium">Generated notes</h2>

      {notePairs.length > 0 ? (
        <>
          <p className="mb-4 text-sm text-muted-foreground">
            Each pair shows the onbeat on the left and the offbeat on the right. A dot marks left-hand contact.
          </p>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-6">
            {notePairs.map((pair, i) => {
              const on = getQuadrantStrings(pair.onBeat);
              const off = getQuadrantStrings(pair.offBeat);
              const onBeatIndex = typeof pair.onBeat?.beat_index === 'number' ? pair.onBeat.beat_index : null;
              const offBeatIndex = typeof pair.offBeat?.beat_index === 'number' ? pair.offBeat.beat_index : null;
              const label = onBeatIndex !== null || offBeatIndex !== null
                ? `${onBeatIndex !== null ? onBeatIndex : '-'} / ${offBeatIndex !== null ? offBeatIndex : '-'}`
                : null;
              return (
                <div
                  key={`pair-${i}-${onBeatIndex ?? 'x'}-${offBeatIndex ?? 'y'}`}
                  className="rounded-xl border border-primary/5 bg-white/40 p-2 sm:p-3"
                >
                  <div className="mb-2 flex flex-wrap items-center justify-between text-xs text-muted-foreground">
                    <span>Pair {i + 1}</span>
                    <span>{label}</span>
                  </div>

                  <div className="relative h-28 rounded-lg bg-accent/40">
                    <div className="absolute bottom-1 left-1/2 top-1 border-l border-dashed border-primary/25" />
                    <div className="absolute left-1 right-1 top-1/2 border-t border-dashed border-primary/25" />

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

                    <div className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 whitespace-nowrap rounded-full bg-card px-2 py-0.5 text-xs text-muted-foreground">
                      on | off
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
          <p className="mt-4 text-xs text-muted-foreground">
            The first strings appear at the top left and bottom right. The other two corners show any second strings.
          </p>
        </>
      ) : (
        <div className="text-sm text-muted-foreground">
          No beat-aligned notes were detected for this video.
        </div>
      )}
    </section>
  );
};

export default MusicalNotesDisplay;
