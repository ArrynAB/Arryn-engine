/*
 * Catroid: An on-device visual programming system for Android devices
 * Copyright (C) 2010-2023 The Catrobat Team
 * (<http://developer.catrobat.org/credits>)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Affero General Public License as
 * published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version.
 *
 * An additional term exception under section 7 of the GNU Affero
 * General Public License, version 3, is available at
 * http://developer.catrobat.org/license_additional_term
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU Affero General Public License for more details.
 *
 * You should have received a copy of the GNU Affero General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
package org.catrobat.catroid.stage;

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.function.Consumer;

/** Keeps per-frame actions stable when scripts create or delete sprites during a pass. */
final class FrameScriptCache<O, A> {
    private static final class Entry<A> {
        final A action;
        boolean active = true;

        Entry(A action) {
            this.action = action;
        }
    }

    private final List<Entry<A>> entries = new ArrayList<>();
    private final IdentityHashMap<O, List<Entry<A>>> byOwner = new IdentityHashMap<>();
    private int activeCount;
    private int iterationDepth;
    private boolean needsCompaction;

    void add(O owner, A action) {
        Entry<A> entry = new Entry<>(action);
        entries.add(entry);
        byOwner.computeIfAbsent(owner, ignored -> new ArrayList<>()).add(entry);
        activeCount++;
    }

    void removeOwner(O owner) {
        List<Entry<A>> removed = byOwner.remove(owner);
        if (removed == null) {
            return;
        }
        for (Entry<A> entry : removed) {
            entry.active = false;
        }
        activeCount -= removed.size();
        needsCompaction = true;
        if (activeCount == 0 && iterationDepth == 0) {
            compact();
        }
    }

    void clear() {
        byOwner.clear();
        activeCount = 0;
        if (iterationDepth == 0) {
            entries.clear();
            needsCompaction = false;
        } else {
            for (Entry<A> entry : entries) {
                entry.active = false;
            }
            needsCompaction = true;
        }
    }

    boolean isEmpty() {
        return activeCount == 0;
    }

    void forEachActive(Consumer<A> consumer) {
        if (iterationDepth == 0) {
            compact();
        }
        int end = entries.size();
        iterationDepth++;
        try {
            for (int i = 0; i < end; i++) {
                Entry<A> entry = entries.get(i);
                if (entry.active) {
                    consumer.accept(entry.action);
                }
            }
        } finally {
            iterationDepth--;
            if (iterationDepth == 0) {
                compact();
            }
        }
    }

    private void compact() {
        if (needsCompaction) {
            entries.removeIf(entry -> !entry.active);
            needsCompaction = false;
        }
    }
}
