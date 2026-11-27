# Out-of-context implementation of fv_top on the Zynq-7020 of a PYNQ-Z2, for
# its resource and timing reports and for the functional netlist that the
# post-route simulation compares with the RTL.
#
# vivado -mode batch -source impl_ooc.tcl -tclargs \
#   <out_dir> <df 0|1|2> <rows> <cols> <depth> <period_ns> <threads> <rtl files...>

set out     [lindex $argv 0]
set df      [lindex $argv 1]
set rows    [lindex $argv 2]
set cols    [lindex $argv 3]
set depth   [lindex $argv 4]
set period  [lindex $argv 5]
set threads [lindex $argv 6]
set srcs    [lrange $argv 7 end]
set acc     [expr {[info exists ::env(ACC_BITS)] ? $::env(ACC_BITS) : 32}]

set_param general.maxThreads $threads
set part xc7z020clg400-1
file mkdir $out

read_verilog $srcs
synth_design -top fv_top -part $part -mode out_of_context \
  -generic DF=$df -generic PE_ROWS=$rows -generic PE_COLS=$cols -generic DEPTH=$depth -generic ACC_BITS=$acc
create_clock -name aclk -period $period [get_ports aclk]
opt_design
place_design
route_design

report_utilization -file $out/util.txt
report_utilization -hierarchical -hierarchical_depth 4 -file $out/util_hier.txt
report_timing_summary -max_paths 5 -file $out/timing.txt
write_verilog -mode funcsim -force $out/fv_top_funcsim.v

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set fh [open $out/result.json w]
puts $fh "{\"df\": $df, \"rows\": $rows, \"cols\": $cols, \"depth\": $depth, \"period_ns\": $period, \"wns_ns\": $wns}"
close $fh
