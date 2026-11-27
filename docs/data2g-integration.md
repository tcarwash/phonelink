# Phonelink as a Data2G application

The project should remain a standalone codec/application, rather than
modifying Data2G. The existing independent Data2G checkout at
/storage5/dev/Data2G is read-only from this project.

Data2G docs/broadcast.md documents implemented KISS named broadcast groups.
The user guide lists default command TCP port **8300**, KISS **8100**.
A prospective Phonelink application would issue:

~~~text
BCAST OPEN PHONELINK FROM AG7SU
# Reply: BCAST PORT n
BCAST MODE n <supported-mode>
# Or BCAST MODE n AUTO <fallback-mode>
~~~

The group PHONELINK is 9 letters (allowed; not a valid callsign). The FROM
callsign is part of the **Data2G control/broadcast metadata**, never
vocoder/acoustic-unit bytes. A PC can resolve it into an explicitly approved
downloaded voice pack through its own callsign-keyed external registry/cache.
The voice pack does not travel over HF. A claimed callsign alone is not proof
of identity or permission to obtain the corresponding voice.

Proposed architecture:

~~~text
PC microphone -> speech acoustic tokenizer -> transport frame
  -> Data2G KISS broadcast group -> HF radio

HF radio -> Data2G KISS group -> frame depacketizer+jitter buffer
  -> acoustic renderer -> PC speaker conditioned from cached voice pack
                  \----> constrained K6 generic on-radio renderer
~~~

The planned app layer must add packet sequence IDs, CRC/erasure handling,
sample clocks, PTT burst boundaries, codebook negotiation, jitter buffers,
silence compression, and packet loss concealment. Match block size/airtime to
Data2G's MODES output. Use real modem+RFSim tests rather than only abstract
bit errors. KISS/VARA command sockets must remain bound to trusted interfaces.

This integration is **proposed, not implemented**. The training workbench
does not transmit, open a KISS socket, or modify Data2G or Flux. Licensing:
Data2G is Artistic License 2.0 with an additional embedding permission;
recheck conditions before redistributing any combined executable.
