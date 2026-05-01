# Functions for generating gridworld PDDL problems
using PDDL

"Converts ASCII gridworlds to PDDL problem."
function ascii_to_pddl(str::String, name="doors-keys-gems-problem")
    rows = split(str, "\n", keepempty=false)
    width, height = maximum(length.(strip.(rows))), length(rows)
    
    locs, doors, keys, gems = Const[], Const[], Const[], Const[]
    init = Term[]
    goal = pddl"(true)"

    grid = fill(false, height, width)
    for (y, row) in enumerate(rows)
        for (x, char) in enumerate(strip(row))
            if char != 'W'
                grid[y, x] = true
                l = Const(Symbol("loc_$(x)_$(y)"))
                push!(locs, l)
                append!(init, parse_pddl("(= (loc-x $l) $x)", "(= (loc-y $l) $y)"))
            end
        end
    end

    for y in 1:height, x in 1:width
        if grid[y, x]
            l1 = Const(Symbol("loc_$(x)_$(y)"))
            # Check Right
            if x < width && grid[y, x+1]
                l2 = Const(Symbol("loc_$(x+1)_$(y)"))
                append!(init, parse_pddl("(conn $l1 $l2)", "(conn $l2 $l1)"))
            end
            # Check Down
            if y < height && grid[y+1, x]
                l2 = Const(Symbol("loc_$(x)_$(y+1)"))
                append!(init, parse_pddl("(conn $l1 $l2)", "(conn $l2 $l1)"))
            end
        end
    end

    for (y, row) in enumerate(rows)
        for (x, char) in enumerate(strip(row))
            l = Const(Symbol("loc_$(x)_$(y)"))
            if char == 'D'
                d = Const(Symbol("door$(length(doors)+1)"))
                push!(doors, d)
                append!(init, parse_pddl("(at-item $d $l)", "(locked $d)", 
                                         "(= (xloc $d) $x)", "(= (yloc $d) $y)"))
            elseif char == 'k'
                k = Const(Symbol("key$(length(keys)+1)"))
                push!(keys, k)
                append!(init, parse_pddl("(at-item $k $l)", 
                                         "(= (xloc $k) $x)", "(= (yloc $k) $y)"))
            elseif char == 'g' || char == 'G'
                g = Const(Symbol("gem$(length(gems)+1)"))
                push!(gems, g)
                append!(init, parse_pddl("(at-item $g $l)", 
                                         "(= (xloc $g) $x)", "(= (yloc $g) $y)"))
                if char == 'G' 
                    goal = parse_pddl("(has $g)") 
                end
            elseif char == 's'
                append!(init, parse_pddl("(at-agent $l)", "(= (xpos) $x)", "(= (ypos) $y)"))
            end
        end
    end

    objtypes = merge(Dict(l => :loc for l in locs),
                     Dict(d => :door for d in doors),
                     Dict(k => :key for k in keys),
                     Dict(g => :gem for g in gems))

    return GenericProblem(Symbol(name), Symbol("doors-keys-gems"), 
                          [locs; doors; keys; gems], objtypes, init, goal, nothing, nothing)
end

function load_ascii_problem(path::AbstractString)
    str = open(f->read(f, String), path)
    return ascii_to_pddl(str)
end

function convert_ascii_problem(path::String)
    str = open(f->read(f, String), path)
    str = ascii_to_pddl(str)
    new_path = splitext(path)[1] * ".pddl"
    write(new_path, write_problem(str))
    return new_path
end
