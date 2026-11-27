# Power of a routed variant with the simulated switching activity annotated.
#   vivado -mode batch -source power_saif.tcl -tclargs <hw> <out_dir>
lassign $argv hw out
open_checkpoint [file join $out routed.dcp]
read_saif -file [file join $out act.saif] -strip_path tb_power/dut
set punit W
if {![catch {set_units -power mW}]} { set punit mW }
report_power -file [file join $out power_saif.rpt]
proc grab {text pat} {
    if {[regexp $pat $text -> v]} { return $v }
    return "null"
}
set p [report_power -return_string]
set ptot [grab $p {Total On-Chip Power \(m?W\)\s*\|\s*([0-9.]+)}]
set pdyn [grab $p {Dynamic \(m?W\)\s*\|\s*([0-9.]+)}]
set psta [grab $p {Device Static \(m?W\)\s*\|\s*([0-9.]+)}]
set pclk [grab $p {\|\s*Clocks\s*\|\s*([<0-9.]+)}]
set plog [grab $p {\|\s*Slice Logic\s*\|\s*([<0-9.]+)}]
set psig [grab $p {\|\s*Signals\s*\|\s*([<0-9.]+)}]
set conf [grab $p {Confidence Level\s*\|\s*([A-Za-z]+)}]
set mtch [grab $p {Design Nets Matched\s*\|\s*([^|]*?)\s*\|}]
set fh [open [file join $out result_saif.json] w]
puts $fh [format {{"hw": "%s", "p_total": %s, "p_dynamic": %s, "p_static": %s, "p_clocks": "%s", "p_logic": "%s", "p_signals": "%s", "power_confidence": "%s", "nets_matched": "%s", "power_unit": "%s"}} \
    $hw $ptot $pdyn $psta $pclk $plog $psig $conf $mtch $punit]
close $fh
puts "SAIF_RESULT_WRITTEN $hw"
