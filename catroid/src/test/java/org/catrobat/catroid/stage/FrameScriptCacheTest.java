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

import org.junit.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

public class FrameScriptCacheTest {
    @Test
    public void removingCloneDoesNotRebuildOrRemoveOtherOwners() {
        FrameScriptCache<Object, String> cache = new FrameScriptCache<>();
        Object original = new Object();
        Object clone = new Object();
        cache.add(original, "original");
        cache.add(clone, "clone-1");
        cache.add(clone, "clone-2");
        cache.removeOwner(clone);
        List<String> actual = new ArrayList<>();
        cache.forEachActive(actual::add);
        assertEquals(Arrays.asList("original"), actual);
    }

    @Test
    public void deletionDuringPassDoesNotSkipNextSurvivingAction() {
        FrameScriptCache<Object, String> cache = new FrameScriptCache<>();
        Object first = new Object();
        Object second = new Object();
        Object third = new Object();
        cache.add(first, "first");
        cache.add(second, "second");
        cache.add(third, "third");
        List<String> actual = new ArrayList<>();
        cache.forEachActive(action -> {
            actual.add(action);
            if ("first".equals(action)) {
                cache.removeOwner(first);
                cache.removeOwner(second);
            }
        });
        assertEquals(Arrays.asList("first", "third"), actual);
        actual.clear();
        cache.forEachActive(actual::add);
        assertEquals(Arrays.asList("third"), actual);
    }

    @Test
    public void additionsDuringPassStartOnNextPass() {
        FrameScriptCache<Object, String> cache = new FrameScriptCache<>();
        Object original = new Object();
        cache.add(original, "original");
        List<String> actual = new ArrayList<>();
        cache.forEachActive(action -> {
            actual.add(action);
            cache.add(new Object(), "clone");
        });
        assertEquals(Arrays.asList("original"), actual);
        actual.clear();
        cache.forEachActive(actual::add);
        assertEquals(Arrays.asList("original", "clone"), actual);
    }

    @Test
    public void rebuildDuringPassDoesNotRunOldOrNewActionsPrematurely() {
        FrameScriptCache<Object, String> cache = new FrameScriptCache<>();
        cache.add(new Object(), "old-1");
        cache.add(new Object(), "old-2");
        List<String> actual = new ArrayList<>();
        cache.forEachActive(action -> {
            actual.add(action);
            cache.clear();
            cache.add(new Object(), "new");
        });
        assertEquals(Arrays.asList("old-1"), actual);
        actual.clear();
        cache.forEachActive(actual::add);
        assertEquals(Arrays.asList("new"), actual);
        cache.clear();
        assertTrue(cache.isEmpty());
    }

    @Test
    public void largeCloneChurnKeepsStableOriginal() {
        FrameScriptCache<Object, String> cache = new FrameScriptCache<>();
        Object original = new Object();
        cache.add(original, "original");
        for (int i = 0; i < 10000; i++) {
            Object clone = new Object();
            cache.add(clone, "clone");
            cache.removeOwner(clone);
        }
        List<String> actual = new ArrayList<>();
        cache.forEachActive(actual::add);
        assertEquals(Arrays.asList("original"), actual);
    }
}
