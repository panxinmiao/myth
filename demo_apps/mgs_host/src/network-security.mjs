import net from "node:net";

export function isLoopbackAddress(value) {
    const address = String(value ?? "").trim().toLowerCase();
    if (address === "localhost" || address === "::1") return true;
    if (address.startsWith("::ffff:")) return isLoopbackAddress(address.slice("::ffff:".length));
    if (net.isIP(address) === 4) return Number(address.split(".", 1)[0]) === 127;
    return false;
}

export function requireLoopbackPeer(remoteAddress) {
    if (!isLoopbackAddress(remoteAddress)) {
        const error = new Error("The local prototype accepts connections only from a loopback peer");
        error.code = "LOOPBACK_PEER_REQUIRED";
        throw error;
    }
}
