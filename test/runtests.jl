using KomaInterface, Test
using KomaInterface: mtrk_eval

@testset "mtrk equations" begin
    settings = Dict{String,Any}("TR" => 9800, "TE" => "4200")
    @test mtrk_eval("set(TE)/2+(-770)", settings) == 1330
    @test mtrk_eval("2*ctr(2)-5", settings, [2 => 3]) == 1
    @test mtrk_eval("ctr(7)+1", settings) == 1                         # a counter which was not set is 0
    @test mtrk_eval("7%3", settings) == 1

    # int() rounds as on the scanner, halves away from zero; floor() rounds down
    @test [mtrk_eval("int(ctr(2)/3)", settings, [2 => c]) for c in 0:5] == [0, 0, 1, 1, 1, 2]
    @test [mtrk_eval("floor(ctr(2)/3)", settings, [2 => c]) for c in 0:5] == [0, 0, 0, 1, 1, 1]
    @test mtrk_eval("int(2.5)", settings) == 3
    @test mtrk_eval("int(-2.5)", settings) == -3

    # nothing else is evaluated
    for text in ("run(`whoami`)", "exit()", "Base.exit()", "include(\"x.jl\")", "x = 1", "(exit(); 1)",
                 "@eval 1", "[1,2]", "eval(1)", "\$(exit())")
        @test_throws ArgumentError mtrk_eval(text, settings)
    end
    @test_throws ArgumentError mtrk_eval("set(missing)", settings)
end
