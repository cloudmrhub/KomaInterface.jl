# Equations of .mtrk files. The text comes from a file that a user can upload, so it is walked by this small
# interpreter and never handed to `eval`.

const MTRK_FUNCTIONS = Dict{Symbol,Function}(
    :+ => +, :- => -, :* => *, :/ => /, :^ => ^, :% => rem,
    :abs => abs, :sqrt => sqrt, :exp => exp, :log => log, :sin => sin, :cos => cos, :tan => tan,
    :min => min, :max => max, :floor => floor, :ceil => ceil, :trunc => trunc,
    # The scanner evaluates equations with fparser, whose int() rounds to the nearest integer, halves away from zero
    # (fp_int in mtrk_seq/extrasrc/fpaux.hh). The scanner is followed: write floor() to round down.
    :int => x -> round(x, RoundNearestTiesAway))

"""
    mtrk_eval(text, settings, counters)

Value of the equation `text`, with `set(name)` taken from `settings` and `ctr(id)` from `counters` (0 if not set).
"""
function mtrk_eval(text::AbstractString, settings, counters=())
    return mtrk_eval(Meta.parse(text), settings, Dict(counters), text)
end
mtrk_eval(x::Real, settings, counters, text) = Float64(x)
mtrk_eval(x::Symbol, settings, counters, text) =
    x === :pi ? Float64(π) : throw(ArgumentError("unknown name \"$x\" in equation \"$text\""))
mtrk_eval(x, settings, counters, text) = throw(ArgumentError("equation \"$text\" is not supported"))
function mtrk_eval(x::Expr, settings, counters, text)
    x.head === :call || throw(ArgumentError("equation \"$text\" is not supported"))
    f = x.args[1]
    if f === :set
        name = string(x.args[2])
        haskey(settings, name) || throw(ArgumentError("setting \"$name\" of equation \"$text\" is not defined"))
        value = settings[name]
        return Float64(value isa AbstractString ? parse(Float64, value) : value)
    end
    arguments = [mtrk_eval(a, settings, counters, text) for a in x.args[2:end]]
    f === :ctr && return Float64(get(counters, Int(only(arguments)), 0))
    haskey(MTRK_FUNCTIONS, f) || throw(ArgumentError("function \"$f\" of equation \"$text\" is not supported"))
    return Float64(MTRK_FUNCTIONS[f](arguments...))
end
