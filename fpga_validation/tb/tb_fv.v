// Gate testbench of the FPGA replay: an AXI4-Lite master that executes the
// bus program written by fpga_validation/host/fv_pack.py.
//
// Program file (+PROG=<file>, default fv_prog.txt): one "op addr data" line in
// hex per operation, addr being fv_core's word address.
//   0  write data to addr
//   1  write data to addr (CTRL start), then poll CTRL until the run is done
//   2  read addr and append the word to fv_out.txt
// The board executes the same list through PYNQ MMIO.

`timescale 1ns/1ps

module tb_fv;

    parameter integer DF      = 0;
    parameter integer PE_ROWS = 4;
    parameter integer PE_COLS = 4;
    parameter integer DEPTH   = 512;
    parameter integer ACC_BITS = 32;

    reg         aclk = 1'b0;
    reg         aresetn = 1'b0;
    always #5 aclk = ~aclk;

    reg  [20:0] awaddr;  reg awvalid;  wire awready;
    reg  [31:0] wdata;   reg wvalid;   wire wready;
    wire [1:0]  bresp;   wire bvalid;  reg  bready;
    reg  [20:0] araddr;  reg arvalid;  wire arready;
    wire [31:0] rdata;   wire [1:0] rresp; wire rvalid; reg rready;

    // NETLIST: the placed-and-routed functional netlist from Vivado, whose
    // parameters are already bound.
`ifdef NETLIST
    fv_top dut (
`else
    fv_top #(.DF(DF), .PE_ROWS(PE_ROWS), .PE_COLS(PE_COLS), .DEPTH(DEPTH), .ACC_BITS(ACC_BITS)) dut (
`endif
        .aclk(aclk), .aresetn(aresetn),
        .s_axi_awaddr(awaddr), .s_axi_awprot(3'b000), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(4'hF), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arprot(3'b000), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready)
    );

    // Signals are driven #1 after an edge; a handshake is taken at the next
    // edge if both sides were high just before it.
    task axi_write(input [18:0] a, input [31:0] d);
        reg hs;
        begin
            awaddr = {a, 2'b00}; wdata = d;
            awvalid = 1'b1; wvalid = 1'b1; bready = 1'b1;
            hs = 1'b0;
            while (!hs) begin
                hs = awready && wready;
                @(posedge aclk); #1;
            end
            awvalid = 1'b0; wvalid = 1'b0;
            hs = 1'b0;
            while (!hs) begin
                hs = bvalid;
                @(posedge aclk); #1;
            end
            bready = 1'b0;
        end
    endtask

    task axi_read(input [18:0] a, output [31:0] d);
        reg hs;
        begin
            araddr = {a, 2'b00}; arvalid = 1'b1; rready = 1'b1;
            hs = 1'b0;
            while (!hs) begin
                hs = arready;
                @(posedge aclk); #1;
            end
            arvalid = 1'b0;
            hs = 1'b0;
            while (!hs) begin
                hs = rvalid;
                if (rvalid) d = rdata;
                @(posedge aclk); #1;
            end
            rready = 1'b0;
        end
    endtask

    reg [8191:0] prog_name;
    integer fd, fo, n, polls, runs;
    reg [31:0] op, addr, val, d;

    initial begin
        awaddr = 0; awvalid = 0; wdata = 0; wvalid = 0; bready = 0;
        araddr = 0; arvalid = 0; rready = 0;
        if (!$value$plusargs("PROG=%s", prog_name)) prog_name = "fv_prog.txt";
        fd = $fopen(prog_name, "r");
        if (fd == 0) begin $display("ERROR: cannot open program"); $finish; end
        fo = $fopen("fv_out.txt", "w");
        // Longer than the 100 ns global set/reset of the post-route netlist.
        repeat (30) @(posedge aclk);
        #1 aresetn = 1'b1;
        @(posedge aclk); #1;
        runs = 0;
        while (!$feof(fd)) begin
            n = $fscanf(fd, "%h %h %h\n", op, addr, val);
            if (n == 3) begin
                if (op == 0) begin
                    axi_write(addr[18:0], val);
                end else if (op == 1) begin
                    axi_write(addr[18:0], val);
                    polls = 0;
                    d = 32'd1;
                    while (!(d[1] && !d[0])) begin
                        axi_read(addr[18:0], d);
                        polls = polls + 1;
                        if (d[2]) begin
                            $display("ERROR: length error reported by fv_core");
                            $finish;
                        end
                        if (polls > 100000) begin
                            $display("ERROR: run did not finish");
                            $finish;
                        end
                    end
                    runs = runs + 1;
                end else if (op == 2) begin
                    axi_read(addr[18:0], d);
                    $fwrite(fo, "%08x\n", d);
                end
            end
        end
        $fclose(fo);
        $fclose(fd);
        $display("FV_DONE runs=%0d", runs);
        $finish;
    end

endmodule
