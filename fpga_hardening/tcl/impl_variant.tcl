# Implement one hardened-array variant out of context and record its cost.
#
#   vivado -mode batch -nojournal -log <out>/vivado.log -source impl_variant.tcl \
#          -tclargs <hw> <top> <out_dir> <part> <period_ns> <threads> <src.v> ...
#
# Synthesis, placement and routing run with default directives, the same for
# every variant. The array is implemented out of context: its buses are wider
# than any package, and the cost of interest is the array's own. Power is
# Vivado's vectorless estimate at default activity (inputs toggle 12.5 % of
# cycles, static probability 0.5), propagated through the netlist.

if {$argc < 7} {
    puts "usage: impl_variant.tcl hw top out part period threads src..."
    exit 2
}
lassign $argv hw top out part period threads
set srcs [lrange $argv 6 end]
file mkdir $out
set_param general.maxThreads $threads

foreach f $srcs { read_verilog $f }
set xdc [file join $out clk.xdc]
set fh [open $xdc w]
puts $fh "create_clock -name clk -period $period \[get_ports clk\]"
puts $fh "set_property HD.CLK_SRC BUFGCTRL_X0Y0 \[get_ports clk\]"
close $fh
read_xdc -mode out_of_context $xdc

set t0 [clock seconds]
synth_design -top $top -part $part -mode out_of_context
report_utilization -file [file join $out util_synth.rpt]
opt_design
place_design
route_design
set t1 [clock seconds]

report_utilization -file [file join $out util_route.rpt]
report_timing_summary -max_paths 3 -file [file join $out timing.rpt]
catch {set_switching_activity -default_toggle_rate 12.5 -default_static_probability 0.5}
set punit W
if {![catch {set_units -power mW}]} { set punit mW }
report_power -file [file join $out power.rpt]
write_checkpoint -force [file join $out routed.dcp]
write_verilog -mode funcsim -force [file join $out funcsim.v]

proc grab {text pat} {
    if {[regexp $pat $text -> v]} { return $v }
    return "null"
}
set u [report_utilization -return_string]
set luts   [grab $u {\|\s*Slice LUTs\*?\s*\|\s*([0-9]+)}]
set ffs    [grab $u {\|\s*Slice Registers\s*\|\s*([0-9]+)}]
set dsps   [grab $u {\|\s*DSPs\s*\|\s*([0-9]+)}]
set slices [grab $u {\|\s*Slice\s*\|\s*([0-9]+)}]
set carry  [grab $u {\|\s*CARRY4\s*\|\s*([0-9]+)}]

set path [lindex [get_timing_paths -max_paths 1 -nworst 1 -setup] 0]
set wns    [get_property SLACK $path]
set levels [get_property LOGIC_LEVELS $path]
set dpd    [get_property DATAPATH_DELAY $path]
set spin   [get_property STARTPOINT_PIN $path]
set epin   [get_property ENDPOINT_PIN $path]

set p [report_power -return_string]
set ptot [grab $p {Total On-Chip Power \(m?W\)\s*\|\s*([0-9.]+)}]
set pdyn [grab $p {Dynamic \(m?W\)\s*\|\s*([0-9.]+)}]
set psta [grab $p {Device Static \(m?W\)\s*\|\s*([0-9.]+)}]
set pclk [grab $p {\|\s*Clocks\s*\|\s*([<0-9.]+)}]
set plog [grab $p {\|\s*Slice Logic\s*\|\s*([<0-9.]+)}]
set psig [grab $p {\|\s*Signals\s*\|\s*([<0-9.]+)}]
set pdsp [grab $p {\|\s*DSPs\s*\|\s*([<0-9.]+)}]
set conf [grab $p {Confidence Level\s*\|\s*([A-Za-z]+)}]

set fh [open [file join $out result.json] w]
puts $fh [format {{"hw": "%s", "top": "%s", "part": "%s", "period_ns": %s, "vivado": "%s", "luts": %s, "ffs": %s, "dsps": %s, "slices": %s, "carry4": %s, "wns_ns": %s, "logic_levels": %s, "datapath_ns": %s, "path_start": "%s", "path_end": "%s", "p_total": %s, "p_dynamic": %s, "p_static": %s, "p_clocks": "%s", "p_logic": "%s", "p_signals": "%s", "p_dsp": "%s", "power_confidence": "%s", "power_unit": "%s", "impl_seconds": %d}} \
    $hw $top $part $period [version -short] $luts $ffs $dsps $slices $carry $wns $levels $dpd \
    $spin $epin $ptot $pdyn $psta $pclk $plog $psig $pdsp $conf $punit [expr {$t1 - $t0}]]
close $fh
puts "RESULT_WRITTEN $hw"
