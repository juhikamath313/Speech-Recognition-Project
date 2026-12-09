#sudo ip addr add 192.168.7.2/24 dev usb0
#sudo ip link set usb0 up
import os
import pty

def triggerinference(remote_user, remote_host, remote_path, password):
    target = "{}@{}:{}".format(remote_user, remote_host, remote_path)
    cmd = [
    "ssh",
    "-o", "StrictHostKeyChecking=no",
    "{}@{}".format(remote_user, remote_host),
    "python3 {}".format(remote_path)
    ]

    pid, master_fd = pty.fork()
    if pid == 0:
        # Child: its stdio is now the pty, and the pty is its controlling terminal
        os.execvp(cmd[0], cmd)

    output = b""
    password_sent = False
    while True:
        try:
            chunk = os.read(master_fd, 1024)
        except OSError:  # EIO on Linux when the child exits
            break
        if not chunk:
            break
        output += chunk
        if not password_sent and b"password:" in output.lower():
            os.write(master_fd, (password + "\n").encode("utf-8"))
            password_sent = True

    os.close(master_fd)
    _, status = os.waitpid(pid, 0)
    if os.WEXITSTATUS(status) != 0:
        raise RuntimeError("SCP failed (exit {}): {}".format(
            os.WEXITSTATUS(status), output.decode("utf-8", "ignore")))
    print("Transfer complete!")
triggerinference(
    remote_user="oceankamath",
    remote_host="raspberrypi.local",  # Or the USB gadget IP, e.g., "192.168.7.2"
    remote_path="srp/command_exec_inference.py",
    password="20070315"
)
