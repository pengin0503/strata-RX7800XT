#pragma once

namespace strata::core {

// A drafter owns its stream and replay buffers. Its mapped records may
// be overwritten after the last asynchronous tail's event completes.
// Independent drafters never share an event, lock, or host allocation.
template<class Event>
class MtpTailFence {
public:
    template<class Create, class Submit>
    bool record(Create create, Submit submit) {
        if (pending_) return false;
        if (!event_) event_ = create();
        if (!event_ || !submit(event_)) return false;
        pending_ = true;
        return true;
    }

    template<class Wait>
    bool wait(Wait wait_event) {
        if (!pending_) return true;
        // An unsuccessful wait does not entitle the caller to refill
        // mapped input. A subsequent successful drain can clear it.
        if (!wait_event(event_)) return false;
        drained();
        return true;
    }

    void drained() { pending_ = false; }

    // Owner drains the stream before release, as for its other events.
    template<class Destroy>
    void release(Destroy destroy) {
        Event ev = event_;
        event_ = Event{};
        drained();
        if (ev) destroy(ev);
    }

private:
    Event event_{};
    bool pending_ = false;
};

}  // namespace strata::core
