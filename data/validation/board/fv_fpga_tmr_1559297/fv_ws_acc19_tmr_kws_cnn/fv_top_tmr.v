// fv_top around fv_core_tmr: the AXI4-Lite slave of rtl/fv_top.v, unchanged, with the
// register-TMR core of the Monte Carlo campaign (fv_core_tmr, word 11 INJ_COPY) inside.
// The hardened PEs are fixed at build time by FV_HSET (bit r*PE_COLS + c), which the
// bitstream job writes into its copy of this file, so the block design sets no new
// parameter. The module keeps the name fv_top for the build scripts.
`ifndef FV_HSET
`define FV_HSET 64'h0000001204041000
`endif

`timescale 1ns/1ps
`default_nettype none

module fv_top #(
    parameter integer DF      = 0,
    parameter integer PE_ROWS = 8,
    parameter integer PE_COLS = 8,
    parameter integer DEPTH   = 512,
    parameter integer ACC_BITS = 32
) (
    input  wire        aclk,
    input  wire        aresetn,

    input  wire [20:0] s_axi_awaddr,
    input  wire [2:0]  s_axi_awprot,
    input  wire        s_axi_awvalid,
    output reg         s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output reg         s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output reg         s_axi_bvalid,
    input  wire        s_axi_bready,

    input  wire [20:0] s_axi_araddr,
    input  wire [2:0]  s_axi_arprot,
    input  wire        s_axi_arvalid,
    output reg         s_axi_arready,
    output reg  [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output reg         s_axi_rvalid,
    input  wire        s_axi_rready
);
    assign s_axi_bresp = 2'b00;
    assign s_axi_rresp = 2'b00;

    reg         bus_we;
    reg  [18:0] bus_waddr;
    reg  [31:0] bus_wdata;
    reg  [18:0] bus_raddr;
    wire [31:0] bus_rdata;

    localparam [PE_ROWS*PE_COLS-1:0] HSET = `FV_HSET;

    fv_core_tmr #(.DF(DF), .PE_ROWS(PE_ROWS), .PE_COLS(PE_COLS), .DEPTH(DEPTH), .ACC_BITS(ACC_BITS), .HSET(HSET)) u_core (
        .clk(aclk), .resetn(aresetn),
        .bus_we(bus_we), .bus_waddr(bus_waddr), .bus_wdata(bus_wdata),
        .bus_raddr(bus_raddr), .bus_rdata(bus_rdata));

    localparam [1:0] W_IDLE = 2'd0, W_ACK = 2'd1, W_RESP = 2'd2;
    reg [1:0] wst;

    always @(posedge aclk) begin
        bus_we <= 1'b0;
        if (!aresetn) begin
            wst <= W_IDLE;
            s_axi_awready <= 1'b0;
            s_axi_wready  <= 1'b0;
            s_axi_bvalid  <= 1'b0;
        end else begin
            case (wst)
                W_IDLE: if (s_axi_awvalid && s_axi_wvalid) begin
                    bus_waddr     <= s_axi_awaddr[20:2];
                    bus_wdata     <= s_axi_wdata;
                    s_axi_awready <= 1'b1;
                    s_axi_wready  <= 1'b1;
                    wst           <= W_ACK;
                end
                W_ACK: begin
                    s_axi_awready <= 1'b0;
                    s_axi_wready  <= 1'b0;
                    bus_we        <= 1'b1;
                    s_axi_bvalid  <= 1'b1;
                    wst           <= W_RESP;
                end
                W_RESP: if (s_axi_bready) begin
                    s_axi_bvalid <= 1'b0;
                    wst          <= W_IDLE;
                end
                default: wst <= W_IDLE;
            endcase
        end
    end

    localparam [1:0] R_IDLE = 2'd0, R_HS = 2'd1, R_WAIT = 2'd2, R_RESP = 2'd3;
    reg [1:0] rst_q;

    always @(posedge aclk) begin
        if (!aresetn) begin
            rst_q         <= R_IDLE;
            s_axi_arready <= 1'b0;
            s_axi_rvalid  <= 1'b0;
            bus_raddr     <= 19'd0;
        end else begin
            case (rst_q)
                R_IDLE: if (s_axi_arvalid) begin
                    bus_raddr     <= s_axi_araddr[20:2];
                    s_axi_arready <= 1'b1;
                    rst_q         <= R_HS;
                end
                R_HS: begin
                    s_axi_arready <= 1'b0;
                    rst_q         <= R_WAIT;
                end
                R_WAIT: begin
                    s_axi_rdata  <= bus_rdata;
                    s_axi_rvalid <= 1'b1;
                    rst_q        <= R_RESP;
                end
                R_RESP: if (s_axi_rready) begin
                    s_axi_rvalid <= 1'b0;
                    rst_q        <= R_IDLE;
                end
            endcase
        end
    end

endmodule

`default_nettype wire
