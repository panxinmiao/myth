export class SingleActiveAdmission {
    #active = false;

    tryAcquire() {
        if (this.#active) return null;
        this.#active = true;
        let released = false;
        return () => {
            if (released) return;
            released = true;
            this.#active = false;
        };
    }

    get active() {
        return this.#active;
    }
}
