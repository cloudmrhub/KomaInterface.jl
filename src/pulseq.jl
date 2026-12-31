# Pulseq files are read by KomaMRI. The steps here only correct how two things of the file are interpreted, so that a .seq
# and the .mtrk it was exported from give the same signal. Files older than Pulseq 1.5 do not store the edge values of
# sampled gradients, nor the center and the purpose of RF pulses.

# KomaMRI takes flip angles up to 90.01° as excitation, which a 90° pulse can miss by rounding
const LEGACY_EXCITATION_LIMIT = 91.0 # degrees

"""
    seq = read_seq_pulseq(filename)

Reads a Pulseq file with KomaMRI and corrects its events. The samples of the file are not changed.

- Gradient edges (before 1.5): KomaMRI extrapolates them. After a last sample of zero the edge gets the opposite sign and a
  false gradient runs from there to the next event of the axis, e.g. through a readout. Such an edge is zero here.
- RF phase: it holds at the start of a pulse in Pulseq and at its center in KomaMRI. With a frequency offset (off-center
  slices) these differ, and the pulses of an echo train lose their phase relation (CPMG condition).
- RF duration: one number for equally spaced samples, as in the `.mtrk` reader, see `center_phase`.
- RF center and purpose (before 1.5): the center is the middle of the pulse, or its peak if that is far off; a pulse is an
  excitation up to 91°. Both only serve to label the k-space trajectory.
"""
function read_seq_pulseq(filename)
    seq = KomaMRI.read_seq(filename)
    legacy = pulseq_version(filename) < v"1.5.0"
    legacy && foreach(clamp_edges!, seq.GR)
    pulses = IdDict{Any,Any}() # events are shared between blocks
    rfs = RF[any(!iszero, rf.A) ? get!(() -> center_phase(rf, legacy), pulses, rf) : rf for rf in seq.RF]
    return Sequence(seq.GR, rfs, seq.ADC, seq.DUR, seq.EXT, seq.DEF)
end

function pulseq_version(filename)
    numbers = Dict("major" => 1, "minor" => 0, "revision" => 0)
    for line in eachline(filename)
        startswith(line, "[") && !startswith(line, "[VERSION]") && break
        fields = split(line)
        length(fields) == 2 && haskey(numbers, fields[1]) || continue
        numbers[fields[1]] = parse(Int, match(r"^\d+", fields[2]).match)
    end
    return VersionNumber(numbers["major"], numbers["minor"], numbers["revision"])
end

"An extrapolated edge does not cross zero"
function clamp_edges!(g)
    g.A isa AbstractVector && length(g.A) > 1 || return g
    g.first*g.A[1]  <= 0 && (g.first = zero(g.first))
    g.last*g.A[end] <= 0 && (g.last = zero(g.last))
    return g
end

"The pulse with its phase at the center instead of the start"
function center_phase(rf, legacy)
    rf.A isa AbstractVector && length(rf.A) > 1 || return rf
    times = rf.T isa AbstractVector ? cumsum([0.0; rf.T])[1:length(rf.A)] : range(0.0, rf.T; length=length(rf.A))
    center = rf.center
    if legacy
        peak = findall(>=(0.99999*maximum(abs, rf.A)), abs.(rf.A))
        center = (times[first(peak)] + times[last(peak)])/2
        abs(center - times[end]/2) < 0.1*times[end] && (center = times[end]/2)
    end
    use = !legacy ? rf.use : KomaMRI.KomaMRIBase.get_flip_angle(rf) <= LEGACY_EXCITATION_LIMIT ?
        KomaMRI.Excitation() : KomaMRI.Refocusing()
    # the samples are at the centers of the raster steps: the pulse starts half a step before the first one
    ϕ = rf.Δf isa Number ? rf.ϕ + 2π*rf.Δf*(center + (times[2] - times[1])/2) : rf.ϕ
    # one duration for equal steps: their sum can end 1e-18 s late, and KomaMRI then drops the phase at the end of the pulse
    steps = rf.T isa AbstractVector ? rf.T : [rf.T]
    T = all(step -> isapprox(step, steps[1]; atol=1e-9), steps) ? round(sum(steps); digits=9) : rf.T
    return RF(rf.A, T, rf.Δf, rf.delay; center, ϕ, use)
end
