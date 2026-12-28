# Overlay mprage.mtrk (read by KomaInterface) and mprage.seq (read by KomaMRI)
# in one window, to compare the alignment of the two versions.
#
#   julia --project=.. compare_mtrk_seq.jl                    # opens at 5273-5291 ms (first readouts)
#   julia --project=.. compare_mtrk_seq.jl 0 50               # opens at 0-50 ms
#   julia --project=.. compare_mtrk_seq.jl 5273 5291 plot.png   # saves instead of showing
#
# Zoom and pan are shared by all panels, the home button returns to the opening
# range. To see the whole sequence: compare_mtrk_seq.jl 0 74800
using KomaMRI
using KomaInterface
using PythonPlot

const Base_ = KomaMRI.KomaMRIBase
const api = joinpath(@__DIR__, "../../mtrk-tools/mtrk_designer_api")

mtrk = KomaInterface.read_seq(joinpath(api, "mprage.mtrk"))
pulseq = KomaMRI.read_seq(joinpath(api, "mprage.seq"))

# All points of one sequence: times in ms; NaN separates the events.
function waveforms(seq)
    g = [(Float64[], Float64[]) for _ in 1:3]        # mT/m
    rf_t, rf_mag = Float64[], Float64[]
    rf_phase_t, rf_phase = Float64[], Float64[]   # µT, deg
    adc_t, adc_phase = Float64[], Float64[]
    start = 0.0
    for i in eachindex(seq.DUR)
        for c in 1:3
            gr = seq.GR[c, i]
            (isempty(gr.A) || all(iszero, gr.A)) && continue
            t = 1e3 .* (start .+ Base_.times(gr))
            append!(g[c][1], first(t), t, last(t))
            append!(g[c][2], 0.0, 1e3 .* Base_.ampls(gr), 0.0)
        end
        rf = seq.RF[1, i]
        if !isempty(rf.A) && !all(iszero, rf.A)
            A = Base_.ampls(rf; freq_in_phase=true)    # phase with the frequency offset
            t = 1e3 .* (start .+ Base_.times(rf))
            append!(rf_t, first(t), t, last(t))
            append!(rf_mag, 0.0, 1e6 .* abs.(A), 0.0)
            # the phase only where there is a pulse, one line per pulse
            on = abs.(A) .> 0.01maximum(abs, A)
            append!(rf_phase_t, t[on], NaN)
            append!(rf_phase, rad2deg.(angle.(A[on])), NaN)
        end
        adc = seq.ADC[i]
        if adc.N > 0
            append!(adc_t, 1e3 .* (start .+ Base_.times(adc)))
            append!(adc_phase, fill(rad2deg(rem2pi(adc.ϕ, RoundNearest)), adc.N))
        end
        start += seq.DUR[i]
    end
    return (; g, rf_t, rf_mag, rf_phase_t, rf_phase, adc_t, adc_phase, duration = start)
end

m, p = waveforms(mtrk), waveforms(pulseq)
println("duration: mtrk $(round(m.duration, digits=4)) s, seq $(round(p.duration, digits=4)) s")
println("ADC samples: mtrk $(length(m.adc_t)), seq $(length(p.adc_t))")

xmin, xmax = length(ARGS) ≥ 2 ? parse.(Float64, ARGS[1:2]) : [5273.0, 5291.0]

fig, axes = subplots(6, 1; sharex=true, figsize=(16, 11), constrained_layout=true)
styles = ((m, "mtrk", (color="tab:blue", linewidth=2.0, linestyle="--")),
          (p, "seq", (color="tab:red", linewidth=1.0, linestyle="--")))
labels = ("|RF| [µT]", "RF phase [deg]", "Gx read [mT/m]", "Gy phase [mT/m]",
          "Gz slice [mT/m]", "ADC phase [deg]")
for (w, name, style) in styles
    panels = ((w.rf_t, w.rf_mag), (w.rf_phase_t, w.rf_phase), w.g...)
    for (k, (t, y)) in enumerate(panels)
        axes[k-1].plot(t, y; label=name, marker=".", markersize=3, style...)
    end
    # one marker per ADC sample
    axes[5].plot(w.adc_t, w.adc_phase; label=name, linestyle="none",
                 marker=name == "mtrk" ? "o" : "x", markersize=4, color=style.color)
end
for (k, label) in enumerate(labels)
    axes[k-1].set_ylabel(label)
    axes[k-1].grid(true; alpha=0.3)
end
axes[0].legend(loc="upper right")
axes[0].set_title("mprage.mtrk (KomaInterface) and mprage.seq (pulseq)")
axes[5].set_xlabel("time [ms]")

axes[0].set_xlim(xmin, xmax)

if length(ARGS) ≥ 3
    fig.savefig(ARGS[3]; dpi=110)
    println("saved ", ARGS[3])
else
    PythonPlot.pyshow()
end
