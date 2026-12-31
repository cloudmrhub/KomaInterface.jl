module KomaInterface

using KomaMRI
using JSON
using StructArrays
using NPZ
using LinearAlgebra
using HDF5
using Logging
using ArgParse

include("./equations.jl")
include("./mtrk.jl")
include("./pulseq.jl")
include("./simulate.jl")

function read_seq(filename::AbstractString)
    endswith(filename,".seq")  && return read_seq_pulseq(filename)
    endswith(filename,".mtrk") && return read_seq_mtrk(filename)
    throw(ArgumentError("File at \"$filename\" does not end in \".mtrk\" or \".seq\""))
end
"""
    write_seq(seq, filename; kwargs...)

`KomaMRI.write_seq` without the mtrk sections of `seq.DEF`, which do not belong
in the definitions of a Pulseq file. `seq` is not changed.
"""
function write_seq(seq::Sequence, filename::AbstractString; kwargs...)
    def = filter(entry -> entry.first != "mtrk", seq.DEF)
    stripped = Sequence(seq.GR, seq.RF, seq.ADC, seq.DUR, seq.EXT, def)
    return KomaMRI.write_seq(stripped, filename; kwargs...)
end
function tryparsedef(::Type{T},s::AbstractString,default;kwarg...) where {T}
    x = tryparse(T,s;kwarg...)
    return isnothing(x) ? default : x
end
function filter_seq(seq::Sequence,tmin::Float64,tmax::Float64)
    t = cumsum(sum(s.DUR) for s in seq)
    ib = searchsortedfirst(t,tmin)
    ie = searchsortedlast(t,tmax)
    return (seq[ib:ie], t[ib:ie])
end

end