# mtrk parser by José E. Cruz Serrallés (Jose.CruzSerralles@nyulangone.org)
# based on the work by Anaïs Artiges and Tobias Block

"""
    seq = read_seq(filename)

Returns the Sequence struct from a Pulseq file with `.seq` extension.

# Arguments
- `filename`: (`::String`) absolute or relative path of the sequence file `.seq`

# Returns
- `seq`: (`::Sequence`) Sequence struct. For an mtrk file, `seq.DEF` holds KomaMRI's
  definitions of the hardware limits and the geometry, and `seq.DEF["mtrk"]` the
  sections "infos", "settings", "instructions", "equations" and "objects"
  RF pulses get their use from the "purpose" of their objects. In 2D sequences with
  several slices the readouts get SLC labels, counted from the lowest slice; those
  of ADC objects named "..._ref" get the REF label (reference scan). The counters
  of the mdh sections "line", "partition", "segment", "average", "repetition",
  "set", "contrast" and "phase" become labels LIN, PAR, SEG, AVG, REP, SET, ECO, PHS

# Examples
```julia-repl
julia> seq_file = joinpath(dirname(pathof(KomaNYU)), "../examples/1.sequences/spiral.mtrk")

julia> seq = read_seq_mtrk(mtrk_file)

julia> plot_seq(seq)
```
"""

# Helper function: returns a function that gets the given key from a collection
_getindex(key::Key) where {Key} = Base.Fix2(Base.getindex,key)
# Helper function: returns a function that gets the given field from a struct
_getfield(s::Symbol) = Base.Fix2(Base.getfield,s)

# Truncates the amplitude or samples of a step to fit within [start, stop]
function pad(x::AbstractArray{T,N},p::NTuple{N,Int}) where {T,N}
    y = similar(x,p)
    y .= zero(T)
    return cat(x,zeros(p...);dims=Val(Base.OneTo(N)))
end
function pad!(x::AbstractVector{T},p::Int) where {T}
    iszero(p) && return x
    return append!(x,similar(x,p) .= zero(T))
end
padto!(x::AbstractVector,n::Int) = pad!(x,max(0,n-length(x)))
function padded!(X::Vararg{AbstractVector,N}) where {N}
    typeassert(N,Integer)
    (iszero(N) || isone(N)) && return X
    M = maximum(length,X)
    for x in X
        append!(x,zeros(M-length(x)))
    end
    return X
end
padded(X::Vararg{AbstractVector,N}) where {N} = padded!(copy.(X)...)

function getamp(steps,::Type{T}=Float64) where {T}
    isempty(steps) && return T[]
    isone(length(steps)) && return first(steps)["amplitude"]
    amps = padded(map(_getindex("amplitude"),steps)...)
    return sum(amps)
end
function log_instructions(instructions::Dict)
    return (Symbol(k) => instructions[k]["steps"] for k in keys(instructions) if haskey(instructions[k],"steps"))
end
# the events of the window from start to stop. Events which ended before start have
# been removed from steps, so these are all events up to the last one starting before
# stop, also if none has started at start yet.
function block_steps(steps,start::Int,stop::Int)
    upper = searchsortedlast(steps,Dict{String,Any}("time"=>stop-1);by=_getindex("time"))
    return view(steps,Base.OneTo(upper))
end
# Value i of an mtrk gradient array lies at (i-1/2)*dt from the start of the event,
# dt = duration/length, as in the .seq files of the mtrk converter. KomaMRI
# spreads N values over N-1 intervals; the delay adds the dt/2.
mtrk_grad(A,duration) = length(A) < 2 ? Grad(A,duration) :
    Grad(A,(length(A)-1)*duration/length(A))
half_raster(c,a) = isempty(c) ? 0.0 : 1e-6*only(c)["duration"]/length(a)/2

# RF samples lie in the middle of their intervals, so that the pulse is centred.
# KomaMRI takes the phase ϕ of a pulse with a frequency offset Δf at its center.
function mtrk_rf(A,duration,delay,Δf,ϕ,purpose="")
    use = mtrk_rf_use(purpose)
    length(A) < 2 && return RF(A,duration,Δf,delay;ϕ,use)
    dt = duration/length(A)
    T = (length(A)-1)*dt
    return RF(A,T,Δf,delay+dt/2;ϕ,center=T/2,use)
end

# KomaMRI needs to know which pulses excite and refocus, e.g. for the k-space; it
# guesses from the flip angle if the purpose is unknown (nothing)
mtrk_rf_use(purpose) =
    purpose == "excitation"  ? KomaMRI.Excitation()  :
    purpose == "refocusing"  ? KomaMRI.Refocusing()  :
    purpose == "preparation" ? KomaMRI.Preparation() :
    purpose == "saturation"  ? KomaMRI.Saturation()  : nothing

# position [m] along the slice axis selected by each excitation pulse, from its
# frequency offset and the slice gradient at its center
function set_slice_positions!(steps)
    slice_grads = [s for s in steps if s["action"] == "slice"]
    for rf in steps
        (rf["action"] == "rf" && rf["purpose"] == "excitation") || continue
        center = rf["time"] + rf["duration"]/2
        for g in slice_grads
            g["time"] ≤ center < g["stop"] || continue
            waveform = g["amplitude"]   # T/m
            i = 1 + floor(Int, (center - g["time"])*length(waveform)/g["duration"])
            iszero(waveform[i]) || (rf["position"] = rf["frequency"]/(42.577e6*waveform[i]))
        end
    end
end

# Pulseq labels of the mdh entries of an ADC which are counters. "slice" is not
# among them: a counter follows the acquisition order, not the slice position
const MTRK_MDH_LABELS = ("line"=>"LIN", "partition"=>"PAR", "segment"=>"SEG",
    "average"=>"AVG", "repetition"=>"REP", "set"=>"SET", "contrast"=>"ECO", "phase"=>"PHS")

# label => value of the counters of the mdh section of an ADC step
function mtrk_mdh_labels(step)
    mdh = get(step,"mdh",Dict())
    counters = get(step,"counters",Pair{Int,Int}[])
    labels = Dict{String,Int}()
    for (name,label) in MTRK_MDH_LABELS
        entry = get(mdh,name,nothing)
        (entry === nothing || get(entry,"type","") != "counter") && continue
        i = findfirst(c->first(c)==entry["counter"],counters)
        labels[label] = i === nothing ? 0 : last(counters[i])
    end
    return labels
end

# Labels of the ADC blocks: those of the mdh sections, SLC counted from the lowest
# slice position, and REF for reference scans. positions maps block => slice
# position [m], mdh maps block => mtrk_mdh_labels
function set_adc_labels!(sequence,positions,references,mdh)
    sorted = sort(unique(values(positions)))
    # excitations of one slice with different gradients differ by rounding only
    slice_starts = [p for (i,p) in enumerate(sorted) if i == 1 || p - sorted[i-1] > 5e-4]
    nslices = length(slice_starts)
    names = unique!(reduce(vcat,[collect(keys(l)) for l in values(mdh)]; init=String[]))
    for i in eachindex(sequence.DUR)
        sequence.ADC[i].N > 0 || continue
        labels = KomaMRI.Extension[]
        nslices > 1 && haskey(positions,i) && push!(labels,
            KomaMRI.LabelSet(searchsortedlast(slice_starts,positions[i])-1,"SLC"))
        isempty(references) || push!(labels, KomaMRI.LabelSet(i in references,"REF"))
        # labels persist from block to block, so every ADC sets all of them
        for name in names
            push!(labels, KomaMRI.LabelSet(get(mdh[i],name,0),name))
        end
        sequence.EXT[i] = labels
    end
end

# N ADC samples, dwell apart, each in the middle of its dwell time
mtrk_adc(N,dwell,delay,Δf,ϕ) = N == 0 ? ADC(0,0.0,delay) : ADC(N,(N-1)*dwell,delay+dwell/2,Δf,ϕ)

# mtrk equations use int() (C conversion, towards zero), which Julia does not have
int(x) = trunc(Int,x)

# value of an equation for the settings and the loop counters; counters which
# have not been set by a loop are 0, as on the scanner
function mtrk_equation(dict,name,counters)
    eq = string(dict.equations[name]["equation"])
    eq = replace(eq, r"set\((\w+)\)" => m -> "(" * string(dict.settings[match(r"\((\w+)\)",m)[1]]) * ")")
    ids = Dict(counters)
    eq = replace(eq, r"ctr\((\d+)\)" => m -> "(" * string(get(ids,parse(Int,match(r"\d+",m).match),0)) * ")")
    return eval(Meta.parse(eq))
end

# an entry which is either a number or a reference to an equation
mtrk_value(dict,x::Real,counters) = x
mtrk_value(dict,x::Nothing,counters) = 0.0
mtrk_value(dict,x::AbstractString,counters) = isempty(x) ? 0.0 : parse(Float64,x)
mtrk_value(dict,x::AbstractDict,counters) = mtrk_equation(dict,x["equation"],counters)

# the mtrk sections which are kept in seq.DEF["mtrk"], as they are in the file
const MTRK_SECTIONS = ("infos","settings","instructions","equations","objects")

# hardware limits of a file without a "system" section or entry, as in mtrk
const MTRK_SYSTEM_DEFAULTS = Dict{String,Any}("gmax_mTm"=>45, "slew_mTm_ms"=>200,
    "rf_ringdown_time_us"=>20, "rf_dead_time_us"=>100, "adc_dead_time_us"=>10,
    "grt_us"=>10, "b0_T"=>2.89)

# KomaMRI's sequence definitions, in SI units, from the mtrk sections
function mtrk_definitions(infos,settings,system)
    # older files do not have all entries
    infos = merge(Dict{String,Any}("pelines"=>1, "slices"=>1, "dz"=>0, "fov"=>0, "seqstring"=>""), Dict{String,Any}(infos))
    sys = merge(MTRK_SYSTEM_DEFAULTS, Dict{String,Any}(system))
    # "fov" [mm] is one number for a square FOV, else [read, phase(, slice)]
    fov = infos["fov"]
    fov_read, fov_phase = fov isa Real ? (fov,fov) : (fov[1],fov[2])
    # With phase oversampling, the settings give the lines which cover "fov"
    # (pe_lines_fov); all "pelines" lines together encode a larger FOV
    fov_phase *= infos["pelines"] / get(settings,"pe_lines_fov",infos["pelines"])
    # z: the slice thickness in 2D, the encoded volume in 3D
    fov_z = !get(infos,"is3D",false) ? infos["dz"] :
            (!(fov isa Real) && length(fov) == 3) ? fov[3] : infos["slices"]*infos["dz"]
    return Dict{String,Any}(
        "B0"                  => sys["b0_T"],
        "MaxGrad"             => 1e-3*sys["gmax_mTm"],          # T/m
        "MaxSlew"             => 1.0*sys["slew_mTm_ms"],        # T/m/s
        "RfRingdownTime"      => 1e-6*sys["rf_ringdown_time_us"],
        "RfDeadTime"          => 1e-6*sys["rf_dead_time_us"],
        "AdcDeadTime"         => 1e-6*sys["adc_dead_time_us"],
        "GradientRasterTime"  => 1e-6*sys["grt_us"],
        "BlockDurationRaster" => 1e-6*sys["grt_us"],
        "FOV"                 => 1e-3 .* [fov_read, fov_phase, fov_z],
        "Nx"                  => get(settings,"base_resolution",infos["pelines"]),
        # parallel imaging acquires every accel-th line: the matrix is a multiple
        # of accel, the lines beyond "pelines" stay zero
        "Ny"                  => cld(infos["pelines"], get(settings,"accel",1)) * get(settings,"accel",1),
        # 2D slices are images of their own, told apart by their SLC labels
        "Nz"                  => get(infos,"is3D",false) ? infos["slices"] : 1,
        "Name"                => infos["seqstring"],
    )
end

function read_seq_mtrk(filename)
    isfile(filename) || throw(ArgumentError("unable to find \"$filename\""))
    @info "Loading mtrk sequence $(basename(filename)) ..."

    ## read the SDL file
    raw_dict = JSON.parse(read(filename,String))
    dict = (;((Symbol(k),raw_dict[k]) for k in ("instructions","objects","arrays","equations","infos","settings"))...)
    # copied before the time equations are replaced and marks are added below
    mtrk = Dict{String,Any}(k => deepcopy(raw_dict[k]) for k in MTRK_SECTIONS)
    haskey(dict.instructions,"main") || throw(ArgumentError("\"main\" block was not defined in \"instructions\" block"))

    ## Interpreting time equations
    for block in values(dict.instructions)
        steps = block["steps"]
        for step in steps
            if haskey(step,"time") && !(step["time"] isa Integer)
                haskey(step["time"],"equation") || throw(ArgumentError("step[\"time\"] must have an \"equation\" field: step = $step"))
                equation_name = step["time"]["equation"]
                # Replace set(<variable>) with its value from dict.settings
                equation_str = string(dict.equations[equation_name]["equation"])
                pattern = r"set\((\w+)\)"
                replaced_eq = equation_str
                for m in eachmatch(pattern, equation_str)
                    varname = m.captures[1]
                    value = string(dict.settings[varname])
                    replaced_eq = replace(replaced_eq, m.match => value)
                end
                step["time"] = Int(eval(Meta.parse(replaced_eq)))
            end
        end
    end

    @debug "Assigning missing mark events" log_instructions(dict.instructions)...
    for block in values(dict.instructions)
        steps = block["steps"]
        any(step["action"] ∈ ("loop","run_block") for step in steps) && continue
        filter!(∈(("rf","grad","adc","mark","calc"))∘_getindex("action"),steps)
        isempty(steps) && continue
        any(==("mark")∘_getindex("action"),steps) && continue
        dur = maximum(steps) do step
            get(step,"time",0) + (haskey(step,"object") ? Int(dict.objects[step["object"]]["duration"]) : 0)
        end
        push!(steps,Dict{String,Any}("action" => "mark","time" => dur))
    end
    @debug "Assigned missing mark events" log_instructions(dict.instructions)...

    steps = deepcopy(dict.instructions["main"]["steps"])
    idx = 1
    # RF spoiling: phase [deg] and its increment, updated by the calc steps
    spoil_phase = 0
    spoil_increment = 0
    @debug "Unrolling and flattening instructions" length(steps)
    while idx ≤ length(steps)
        step = steps[idx]
        action = step["action"]
        if action == "run_block"
            block_steps = deepcopy(dict.instructions[step["block"]]["steps"])
            if haskey(step,"counters")
                # Inline the steps from the referenced block
                block_counter = step["counters"]
                for n in eachindex(block_steps)
                    block_steps[n]["counters"] = block_counter
                end
            end
            splice!(steps,idx,block_steps)
        elseif action == "loop"
            # Unroll the loop into repeated steps, updating counters
            loop_range = step["range"]
            loop_id = step["counter"]
            loop_counters = get(step,"counters",Pair{Int,Int}[])
            loop_steps = [deepcopy(s) for s in step["steps"],_ in Base.OneTo(loop_range)]
            for n in 1:loop_range
                new_counters = copy(loop_counters)
                pushfirst!(new_counters,loop_id => n-1)
                for m in axes(loop_steps,1)
                    loop_steps[m,n]["counters"] = new_counters
                end
            end
            splice!(steps,idx,view(loop_steps,:))
        elseif action == "calc"
            if step["type"] == "float_rfspoil"
                spoil_increment = mod(spoil_increment + step["increment"], 360)
                spoil_phase = mod(spoil_phase + spoil_increment, 360)
            end
            deleteat!(steps,idx)
        elseif !haskey(step,"time") # prune steps without a time (such as init)
            deleteat!(steps,idx)
        else
            step["spoil_phase"] = spoil_phase
            idx += 1
        end
    end

    # update times to reflect global timing
    offset = zero(first(steps)["time"])
    @debug "Unrolled instructions; applying global offsets" length(steps)
    for step in steps
        new_time = step["time"]+offset
        step["time"] = new_time
        if step["action"] == "mark"
            offset = new_time
        end
    end

    # the sequence ends at the last mark, which can be later than the last event
    end_time = offset

    # keep relevant events and sort by start time
    @debug "Filtering for relevant events and sorting" length(steps)
    filter!(∈(("rf","grad","adc"))∘_getindex("action"),steps)
    sort!(steps,by=_getindex("time"))

    # get amplitudes, durations, and stop times
    gammabar = 42.577e6 # Hz/T
    gamma = 2π*gammabar
    @debug "Processing individual steps" length(steps) γ̄=gammabar
    for step in steps
        action = step["action"]
        obj = dict.objects[step["object"]]
        step["duration"] = obj["duration"]
        step["stop"] = step["time"]+step["duration"]
        if action == "rf"
            data = map(Float64,dict.arrays[obj["array"]]["data"])
            @views mag, phase = data[1:2:end], data[2:2:end]
            dt = 1e-6*step["duration"]/length(mag)
            shape = mag.*cis.(phase)
            # normalize by the complex sum, so that negative lobes count as such
            amplitude = deg2rad(obj["flipangle"]).*shape./(abs(sum(shape))*gamma*dt)
            step["amplitude"] = amplitude
            counters = get(step,"counters",Pair{Int,Int}[])
            step["frequency"] = mtrk_value(dict,get(obj,"freq_offset",0),counters)
            # spoiling sets the phase of excitation and refocusing pulses; else
            # the initial phase [deg] of the object applies
            phase = get(obj,"purpose","") ∈ ("excitation","refocusing") ?
                step["spoil_phase"] : mtrk_value(dict,get(obj,"initial_phase",0),counters)
            step["phase"] = deg2rad(mod(phase,360))
            step["purpose"] = get(obj,"purpose","")
        elseif action == "grad"
            if haskey(step,"amplitude")
                amplitude = step["amplitude"]
                if amplitude == "flip"
                    amplitude = -obj["amplitude"]
                elseif haskey(amplitude,"type") && amplitude["type"] == "equation"
                    haskey(step,"counters") || throw(KeyError("counters"))
                    eq = dict.equations[amplitude["equation"]]["equation"]
                    eq = replace(eq, ("ctr($id)" => string(idx) for (id,idx) in step["counters"])...)
                    amplitude = eval(Meta.parse(eq))
                end
            else
                amplitude = obj["amplitude"]
            end
            array = (1e-3*amplitude).*dict.arrays[obj["array"]]["data"]
            step["action"] = step["axis"]
            step["amplitude"] = array

            Δt = step["duration"]÷length(array)
            iszero(Δt) && throw(ArgumentError("gradient array length exceeds step length (duration in μs)"))
        elseif action == "adc"
            # the readout is oversampled within the same duration
            os = get(dict.settings,"readout_os",1)
            step["samples"] = obj["samples"]*os
            step["dwell"] = 1e-9*obj["dwelltime"]/os
            counters = get(step,"counters",Pair{Int,Int}[])
            step["frequency"] = mtrk_value(dict,get(step,"frequency",0),counters)
            phase = mtrk_value(dict,get(step,"phase",0),counters) + step["spoil_phase"]
            step["phase"] = deg2rad(mod(phase,360))
        end
    end

    # 2D: the slice of a readout is that of the excitation before it
    is3D = get(dict.infos,"is3D",false)
    is3D || set_slice_positions!(steps)
    position = nothing
    positions = Dict{Int,Float64}() # ADC block => slice position
    references = Set{Int}()         # ADC blocks of reference scans
    mdh = Dict{Int,Dict{String,Int}}() # ADC block => labels of its mdh section

    # bin steps into overlapping and non-overlapping groups
    @debug "Binning into groups and generating sequence..." numsteps=length(steps)
    all_times = unique!(sort!(reshape(stack([step["time"];step["stop"]] for step in steps),:)))
    !isempty(all_times) && !iszero(first(all_times)) && pushfirst!(all_times,zero(eltype(all_times)))
    end_time > last(all_times) && push!(all_times,end_time)
    @debug "Sorted, unique times" extrema(all_times)
    
    # the time an RF pulse or ADC needs from the start of its block [us]
    system = merge(MTRK_SYSTEM_DEFAULTS, Dict{String,Any}(get(raw_dict,"system",Dict())))
    dead_times = Dict("rf" => Int(system["rf_dead_time_us"]),
                      "adc" => Int(system["adc_dead_time_us"]))

    # Initialize empty sequence containers for each channel
    seq = StructVector{@NamedTuple{read::Grad,phase::Grad,slice::Grad,rf::RF,adc::ADC,dur::Float64}}(undef,0)
    sizehint!(seq,length(all_times)-1)
    @debug "Generating Sequence object"
    i = firstindex(all_times)
    actions = ("read","phase","slice","rf","adc")
    while i < lastindex(all_times)
        start = all_times[i]
        # drop the events which have ended. They are sorted by their start, so only
        # those which have started need a look
        started = searchsortedlast(steps,Dict{String,Any}("time"=>start);by=_getindex("time"))
        for k in started:-1:1
            steps[k]["stop"] ≤ start && deleteat!(steps,k)
        end
        j = i+1
        counts = (0,0,0,0,0)
        # @debug "Before searching" i j counts
        while j < lastindex(all_times)
            stop = all_times[j]
            group = block_steps(steps,start,stop)
            counts = Tuple(count(==(l)∘_getindex("action"),group) for l in actions)
            any(>(1),counts) && break
            j += 1
        end
       # @debug "After first search" i j counts
        while j > i && any(>(1),counts)
            j -= 1
            stop = all_times[j]
            group = block_steps(steps,start,stop)
            counts = Tuple(count(==(l)∘_getindex("action"),group) for l in actions)
        end
        i ≥ j && throw(AssertionError("error parsing block: unable to find window starting at $start μs that contains at most 1 Gy event, 1 Gy event, 1 Gz event, and 1 RF event"))
        stop = all_times[j]
        # An RF pulse or ADC which starts at or soon after the cut would miss its
        # dead time in the next block: cut earlier, but not before the events of
        # this block have ended
        cut = stop
        for step in block_steps(steps,start,stop+maximum(values(dead_times)))
            dead = get(dead_times,step["action"],0)
            step["time"] ≥ stop && (cut = min(cut,step["time"]-dead))
        end
        if cut < stop
            cut = maximum((s["stop"] for s in block_steps(steps,start,stop)); init=cut)
            if start < cut < stop
                insert!(all_times,j,cut)
                stop = cut
            end
        end
        group = block_steps(steps,start,stop)   # only read, no copy needed
        channels = Tuple(filter(==(l)∘_getindex("action"),group) for l in actions)
        A = (getamp.(channels[1:3])..., getamp(channels[4],ComplexF64), isempty(channels[5]) ? 0 : Int(only(channels[5])["samples"]))
        durs   = 1e-6 .* map(c->isempty(c) ? stop-start : Int(only(c)["duration"]),channels)
        delays = 1e-6 .* map(c->isempty(c) ? 0 : Int(only(c)["time"])-start,channels)
        dur    = 1e-6 * (stop-start)
       # @debug "Generating new step..." amplitudes=A durations=durs start stop
       # for (k,c) in enumerate(channels)
       #     @debug "$k" channel=c
       # end
        new_step = (;
             read=mtrk_grad(A[1],durs[1]),
            phase=mtrk_grad(A[2],durs[2]),
            slice=mtrk_grad(A[3],durs[3]),
               rf=isempty(channels[4]) ? mtrk_rf(A[4],durs[4],delays[4],0.0,0.0) :
                  mtrk_rf(A[4],durs[4],delays[4],only(channels[4])["frequency"],only(channels[4])["phase"],only(channels[4])["purpose"]),
              adc=isempty(channels[5]) ? mtrk_adc(0,0.0,delays[5],0.0,0.0) :
                  mtrk_adc(A[5],only(channels[5])["dwell"],delays[5],only(channels[5])["frequency"],only(channels[5])["phase"]),
              dur
        )
        # RF and ADC have their delay set already
        grad_delays = delays[1:3] .+ map(half_raster,channels[1:3],A[1:3])
        foreach((k,delay)->setfield!(getfield(new_step,k),:delay,delay),(1,2,3),grad_delays)
        push!(seq,new_step)
        if !isempty(channels[4])
            position = get(only(channels[4]),"position",position)
        end
        if !isempty(channels[5])
            mdh[length(seq)] = mtrk_mdh_labels(only(channels[5]))
            position === nothing || (positions[length(seq)] = position)
            # a reference scan has an ADC object named "..._ref"
            endswith(only(channels[5])["object"],"_ref") && push!(references,length(seq))
        end
        i = max(j,i+1)
    end
    grad = stack((seq.read,seq.phase,seq.slice);dims=1)
    sequence = Sequence(grad,reshape(seq.rf,1,:),seq.adc,seq.dur)
    set_adc_labels!(sequence,positions,references,mdh)
    
    ## fill sequence header with metadata from the file
    merge!(sequence.DEF, mtrk_definitions(dict.infos,dict.settings,get(raw_dict,"system",Dict())))
    sequence.DEF["FileName"] = filename
    sequence.DEF["AdcRasterTime"] = 1.0e-7
    sequence.DEF["RadiofrequencyRasterTime"] = 1.0e-6
    sequence.DEF["TotalDuration"] = sum(sequence.DUR)
    sequence.DEF["mtrk"] = mtrk

    ## Print sequence info and return
    @info "$sequence"

    return sequence
end
