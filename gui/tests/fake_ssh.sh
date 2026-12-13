#!/bin/sh
# Stand-in for the OpenSSH client in the tests of diffmicro-gui (no ssh server needed): parses the options the GUI
# passes, then runs the remote command on this computer the way sshd does, i.e. "$SHELL -c '<command>'" with the
# command words joined by spaces (here: sh -c). The quoting of the GUI is thus exercised through two shells as with
# a real server.
#   FAKE_SSH_LOG=<file>      appends one line per call: the arguments, separated by " | "
#   FAKE_SSH_FAIL=auth       prints OpenSSH's authentication failure and exits 255
#   FAKE_SSH_FAIL=hostkey    prints OpenSSH's unknown host key failure and exits 255
#   FAKE_SSH_FAIL=changed    prints OpenSSH's changed host key warning and exits 255
#   FAKE_SSH_FAIL=refused    prints "connect to host ... Connection refused" and exits 255
#   FAKE_SSH_FAIL=mux        calls with -o ControlMaster=...: prints OpenSSH's error for a control socket that cannot
#                            be created and exits 255 (connection sharing broken); calls without it work
#   FAKE_SSH_FAIL_FILE=<f>   as FAKE_SSH_FAIL, read from a file at each call (to change it during a test)
if [ -n "$FAKE_SSH_LOG" ]; then
	first=1
	for a in "$@"; do
		if [ $first = 1 ]; then printf '%s' "$a" >> "$FAKE_SSH_LOG"; first=0; else printf ' | %s' "$a" >> "$FAKE_SSH_LOG"; fi
	done
	printf '\n' >> "$FAKE_SSH_LOG"
fi
batch=no
control=
while [ $# -gt 0 ]; do
	case "$1" in
		-o) [ "$2" = "BatchMode=yes" ] && batch=yes
			case "$2" in ControlPath=*) control=${2#ControlPath=} ;; esac
			shift 2 ;;
		-p|-i|-l|-F|-S|-J|-c|-m|-E|-b|-L|-R|-D|-W|-O|-Q|-w|-e|-I|-B) shift 2 ;;
		--) shift; break ;;
		-*) shift ;;
		*) break ;;
	esac
done
host=$1
shift
if [ "$batch" != yes ]; then
	echo "fake_ssh: the GUI must always pass -o BatchMode=yes" >&2
	exit 254
fi
fail=$FAKE_SSH_FAIL
if [ -n "$FAKE_SSH_FAIL_FILE" ] && [ -r "$FAKE_SSH_FAIL_FILE" ]; then fail=$(cat "$FAKE_SSH_FAIL_FILE"); fi
case "$fail" in
	auth) echo "user@$host: Permission denied (publickey,password)." >&2; exit 255 ;;
	hostkey) printf 'No ED25519 host key is known for %s and you have requested strict checking.\r\nHost key verification failed.\r\n' "$host" >&2; exit 255 ;;
	changed) printf '@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\n@    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!     @\n@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\nHost key verification failed.\n' >&2; exit 255 ;;
	refused) echo "ssh: connect to host $host port 22: Connection refused" >&2; exit 255 ;;
	mux) if [ -n "$control" ]; then echo "unix_listener: cannot bind to path $control.XXXXXXXXXXXXXXXX: No such file or directory" >&2; exit 255; fi ;;
esac
# sshd: the words of the command joined by spaces, run by the login shell with -c
exec sh -c "$*"
