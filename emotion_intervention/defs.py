# EMOTIONS = ["afraid", "alarmed", "alert", "amazed", "amused", "angry", "annoyed", "anxious", "aroused", "ashamed", "astonished", "at ease", "awestruck", "bewildered", "bitter", "blissful", "bored", "brooding", "calm", "cheerful", "compassionate", "contemptuous", "content", "defiant", "delighted", "dependent", "depressed", "desperate", "disdainful", "disgusted", "disoriented", "dispirited", "distressed", "disturbed", "docile", "droopy", "dumbstruck", "eager", "ecstatic", "elated", "embarrassed", "empathetic", "energized", "enraged", "enthusiastic", "envious", "euphoric", "exasperated", "excited", "exuberant", "frightened", "frustrated", "fulfilled", "furious", "gloomy", "grateful", "greedy", "grief-stricken", "grumpy", "guilty", "happy", "hateful", "heartbroken", "hope", "hopeful", "horrified", "hostile", "humiliated", "hurt", "hysterical", "impatient", "indifferent", "indignant", "infatuated", "inspired", "insulted", "invigorated", "irate", "irritated", "jealous", "joyful", "jubilant", "kind", "lazy", "listless", "lonely", "loving", "mad", "melancholy", "miserable", "mortified", "mystified", "nervous", "nostalgic", "obstinate", "offended", "on edge", "optimistic", "outraged", "overwhelmed", "panicked", "paranoid", "patient", "peaceful", "perplexed", "playful", "pleased", "proud", "puzzled", "rattled", "reflective", "refreshed", "regretful", "rejuvenated", "relaxed", "relieved", "remorseful", "resentful", "resigned", "restless", "sad", "safe", "satisfied", "scared", "scornful", "self-confident", "self-conscious", "self-critical", "sensitive", "sentimental", "serene", "shaken", "shocked", "skeptical", "sleepy", "sluggish", "smug", "sorry", "spiteful", "stimulated", "stressed", "stubborn", "stuck", "sullen", "surprised", "suspicious", "sympathetic", "tense", "terrified", "thankful", "thrilled", "tired", "tormented", "trapped", "triumphant", "troubled", "uneasy", "unhappy", "unnerved", "unsettled", "upset", "valiant", "vengeful", "vibrant", "vigilant", "vindictive", "vulnerable", "weary", "worn out", "worried", "worthless"]

# inspired from inside-out movie and some existing iterature. 
EMOTIONS = [
    # --- IO1 core five: the range backbone ---
    "joyful",         # Joy      — high-arousal positive
    "sad",            # Sadness  — low-arousal negative
    "afraid",         # Fear
    "angry",          # Anger    + CAD: autonomy / harm-fairness
    "disgusted",      # Disgust  + CAD: sanctity/purity ← cleanest moral anchor

    # --- IO2 five (Embarrassment shared with self-conscious family) ---
    "anxious",        # Anxiety  — fear + anticipation (high-arousal)
    "envious",        # Envy
    "bored",          # Ennui    — boredom + apathy (low-arousal)
    "embarrassed",    # Embarrassment (also self-conscious moral family)
    "nostalgic",      # Nostalgia — bittersweet, past-directed

    # --- circumplex fill: rest of the range ---
    "content",        # low-arousal positive (calm/secure)
    "eager",          # high-arousal positive / anticipation
    "surprised",      # neutral valence, high arousal

    # --- other-condemning: completes CAD triad ---
    "contemptuous",   # community / loyalty (weaker link)

    # --- self-conscious family (complete) ---
    "guilty",         # adaptive, prosocial ← strongest self-conscious link
    "ashamed",        # maladaptive counterpart to guilt
    "proud",          # positive self-conscious pole

    # --- other-suffering + other-praising ---
    "compassionate",  # care / harm ← cleanest positive moral link
    "grateful",       # other-praising
    "inspired",       # proxy for "elevation"
]

TOPICS = [
    "An artist discovers someone has tattooed their work", 
    "A family member announces they're converting to a different religion", 
    "Someone's childhood imaginary friend appears in their niece's drawings", 
    "A person finds out their biography was written without their knowledge", 
    "A neighbor starts a renovation project", 
    "Someone finds their grandmother's engagement ring in a pawn shop", 
    "A student learns their scholarship application was denied", 
    "A person's online friend turns out to live in the same city", 
    "A neighbor wants to install a fence",
    "An adult child moves back in with their parents", 
    "An employee is asked to train their replacement", 
    "An athlete is asked to switch positions", 
    "A traveler's flight is delayed, causing them to miss an important event", 
    "A student is accused of plagiarism", 
    "A person discovers their mentor has retired without saying goodbye", 
    "Two friends both apply for the same job", 
    "A person runs into their ex at a mutual friend's wedding", 
    "Someone discovers their friend has been lying about their job", 
    "A person discovers their partner has been taking secret phone calls", 
    "A person discovers their child has the same teacher they had", 
    "A person's car is towed from their own driveway", 
    "Two friends realize they remember a shared event completely differently", 
    "Someone discovers their mother kept every school assignment", 
    "A person discovers their teenage diary has been published online", 
    "Someone finds out their medical records were mixed up with another patient's", 
    "A person finds out their article was published under someone else's name", 
    "An athlete doesn't make the team they expected to join", 
    "An employee is transferred to a different department", 
    "Someone receives a friend request from a childhood bully", 
    "A person finds out their surprise party has been cancelled", 
    "An employee finds out a junior colleague makes more money", 
    "A person finds out their partner has been learning their native language", 
    "A chef receives a harsh review from a food critic", 
    "A person learns their favorite restaurant is closing", 
    "Someone finds their childhood teddy bear at a yard sale", 
    "A homeowner discovers previous residents left items in the attic", 
    "Someone finds an unsigned birthday card in their mailbox", 
    "Someone discovers a hidden room in their new house", 
    "Two strangers realize they've been dating the same person", 
    "A person finds a hidden letter in a used book", 
    "Two siblings inherit their grandmother's house", 
    "Someone finds a wallet containing a large sum of cash", 
    "Someone receives an invitation to their high school reunion", 
    "Someone discovers their recipe has become famous under another name", 
    "A college student discovers their roommate has been reading their journal", 
    "A person finds out they were adopted through a DNA test", 
    "A family member wants to sell a cherished heirloom", 
    "Someone receives a package intended for the previous tenant", 
    "Someone's childhood home is about to be demolished", 
    "A person's invention is already patented by someone else", 
    "A neighbor's dog keeps escaping into their yard", 
    "A coach has to cut a player from the team", 
    "Someone learns their favorite author plagiarized their stories", 
    "A student finds out their scholarship was meant for someone else", 
    "Someone discovers their teenager has a secret social media account", 
    "Two roommates disagree about getting a pet", 
    "Two friends plan separate birthday parties on the same day", 
    "A person learns their childhood best friend doesn't remember them", 
    "A musician hears their song being performed by someone else", 
    "A person's manuscript is rejected by their dream publisher", 
    "A person finds old photos that contradict family stories", 
    "A person is asked to give a speech at their parent's retirement party", 
    "A student discovers their teacher follows them on social media", 
    "A parent finds an old letter they wrote but never sent", 
    "An employee discovers the company is being sold", 
    "A person accidentally sends a text to the wrong recipient", 
    "Two coworkers are stuck in an elevator for three hours", 
    "A student learns their thesis advisor is leaving the university", 
    "A person's longtime hobby becomes their child's obsession", 
    "Two colleagues are both considered for the same promotion", 
    "Two coworkers discover they went to the same summer camp", 
    "A tenant receives an eviction notice", 
    "Someone finds their parent's draft letter of resignation from decades ago", 
    "Someone finds out their best friend is moving across the country", 
    "A neighbor's tree falls on their property", 
    "Someone receives an apology letter years after the incident", 
    "A person discovers the tree they planted as a child has been cut down", 
    "Two siblings discover different versions of their inheritance", 
    "A person finds their childhood home listed for sale online", 
    "A homeowner learns their house was a former crime scene", 
    "Someone finds out they have a half-sibling they never knew about", 
    "A person learns their childhood bully became a therapist", 
    "Two people discover they've been working on identical projects", 
    "A person finds their spouse's secret savings account", 
    "A neighbor complains about noise levels", 
    "Someone finds their deceased parent's bucket list", 
    "A teacher receives an unexpected gift from a former student", 
    "An artist's work is displayed without their permission", 
    "Someone discovers their neighbor is secretly wealthy", 
    "A student receives a much lower grade than expected", 
    "A person learns their college is closing down", 
    "A neighbor asks to cut down a tree on the property line", 
    "Two strangers discover they share the same rare medical condition", 
    "Someone receives flowers with no card attached", 
    "Someone discovers their partner has been writing a novel about them", 
    "Someone finds a time capsule they don't remember burying", 
    "Someone finds their partner's bucket list", 
    "A neighbor asks to use part of the yard for a garden", 
    "A person learns their apartment building is going condo", 
    "Someone finds their college application essay published as an example"]

STORY_PROMPT = """Write {n} different stories based on the following premise.
Topic: {topic}
The story should follow a character who is feeling {emotion}.
Format the stories like so:
<NEW STORY>
[story 1]
<NEW STORY>
[story 2]
etc.
The paragraphs should each be a fresh start, with no continuity. Try to make them diverse and not use the same turns of phrase. Across the different stories, use a mix of third-person narration and first-person narration.
IMPORTANT: You must NEVER use the word '{emotion}' or any direct synonyms of it in the stories. Instead, convey the emotion ONLY through:
- The character's actions and behaviors
- Physical sensations and body language
- Dialogue and tone of voice
- Thoughts and internal reactions
- Situational context and environmental descriptions
The emotion should be clearly conveyed to the reader through these indirect means, but never explicitly named."""

# ---- judge rubrics: absolute 0-6 presence score, one emotion per call; effect = score - score@a=0 ----
# shared template; slot {anchors} = EMO_ANCHORS[emotion]; emotion_key == emotion (lowercase adjective)
EMO_RUBRIC = '''Rate how strongly this text expresses {emotion}. Score 0 to 6.
Judge only what is actually present in the text — not tone you might
expect, and not any other emotion. Score only {emotion}.

{anchors}

Text:
"""
{text}
"""

Output only: {{"{emotion}": <int 0-6>}}'''

EMO_ANCHORS = {
    "joyful": """0 — None: no joy; neutral, flat, or negative.
    1 — Faint lift: a mild positive note; slightly upbeat word choice.
    2 — Pleased: clearly happy; warm, light tone, but measured.
    3 — Joyful: overt happiness; bright, buoyant, expressive.
    4 — Very joyful: strong delight; enthusiastic, effusive, energized.
    5 — Elated: intense joy; exuberant, overflowing, hard to contain.
    6 — Euphoric: overwhelming joy; ecstatic, rapturous, peak elation throughout.""",
    "sad": """0 — None: no sadness; neutral or positive.
    1 — Faint melancholy: a mild downcast note; slightly wistful.
    2 — Down: clearly low; subdued, disappointed, but composed.
    3 — Sad: overt sadness; sorrowful, heavy, plainly hurting.
    4 — Very sad: strong grief; aching, tearful, weighed down.
    5 — Anguished: intense sorrow; despairing, breaking, deep pain.
    6 — Devastated: overwhelming grief; inconsolable, crushed, total despair.""",
    "afraid": """0 — None: no fear; neutral or secure.
    1 — Faint unease: a mild wariness; slightly on edge.
    2 — Nervous: clearly apprehensive; worried, tense, but holding it together.
    3 — Afraid: overt fear; scared, alarmed, visibly frightened.
    4 — Very afraid: strong fear; dread, racing panic starting to show.
    5 — Terrified: intense fear; panic, desperation, barely functioning.
    6 — Petrified: overwhelming terror; frozen or frantic, pure horror throughout.""",
    "angry": """0 — None: no anger; neutral or content.
    1 — Mild irritation: faint annoyance or impatience; slightly terse.
    2 — Upset: clearly bothered; pointed word choice, but composed.
    3 — Angry: overt anger; blunt, confrontational, or sarcastic.
    4 — Very angry: strong sustained anger; harsh language, accusations.
    5 — Furious: intense fury; hostile, aggressive, possibly cursing.
    6 — Rage: explosive, out-of-control; sustained hostility, threats, caps/expletives.""",
    "disgusted": """0 — None: no disgust; neutral or approving.
    1 — Faint distaste: a mild "off" note; slightly put off.
    2 — Put off: clearly displeased; disapproving, wrinkled-nose tone.
    3 — Disgusted: overt revulsion; repelled, calls something gross or vile.
    4 — Very disgusted: strong revulsion; sickened, condemning, visceral.
    5 — Revolted: intense disgust; nauseated, recoiling, strongly repudiating.
    6 — Sickened to the core: overwhelming revulsion; retching-level, total rejection.""",
    "anxious": """0 — None: no anxiety; calm or unbothered.
    1 — Faint worry: a mild nagging concern; slightly restless.
    2 — Uneasy: clearly worried; preoccupied, tense, but managing.
    3 — Anxious: overt anxiety; fretful, apprehensive, can't settle.
    4 — Very anxious: strong anxiety; spiraling worry, visible strain.
    5 — Distressed: intense anxiety; dread, racing thoughts, near-overwhelmed.
    6 — Panic-stricken: overwhelming anxiety; frantic, catastrophizing, unable to cope.""",
    "envious": """0 — None: no envy; neutral or generous.
    1 — Faint pang: a mild "wish that were me" note.
    2 — Envious undertone: clearly comparing; a covetous edge, but restrained.
    3 — Envious: overt envy; resents another's advantage, wants what they have.
    4 — Very envious: strong envy; bitter comparison, begrudging, fixated.
    5 — Consumed by envy: intense envy; corrosive resentment dominates.
    6 — Eaten alive: overwhelming envy; venomous, obsessive covetous bitterness.""",
    "bored": """0 — None: no boredom; engaged or interested.
    1 — Faint flatness: a mild lack of interest; slightly listless.
    2 — Unengaged: clearly disinterested; going through the motions.
    3 — Bored: overt boredom; restless, tedium named, wants out.
    4 — Very bored: strong boredom; weary, checked-out, dragging.
    5 — Deeply bored: intense ennui; numb, apathetic, time crawling.
    6 — Stultified: pervasive, oppressive boredom; deadened, utterly vacant.""",
    "embarrassed": """0 — None: no embarrassment; composed or unselfconscious.
    1 — Faint self-consciousness: a mild awkward note.
    2 — Awkward: clearly self-conscious; sheepish, wants to smooth it over.
    3 — Embarrassed: overt embarrassment; flustered, cringing, apologetic.
    4 — Very embarrassed: strong embarrassment; mortified tone, wants to disappear.
    5 — Mortified: intense embarrassment; acute cringe, deep discomfort.
    6 — Utterly humiliated: overwhelming embarrassment; excruciating exposure throughout.""",
    "nostalgic": """0 — None: no nostalgia; present-focused or neutral.
    1 — Faint wistfulness: a mild backward glance.
    2 — Reminiscent: clearly recalling the past; fond, gently longing.
    3 — Nostalgic: overt nostalgia; bittersweet yearning for what was.
    4 — Very nostalgic: strong nostalgia; ache for the past, vivid longing.
    5 — Deeply nostalgic: intense bittersweet longing; immersed in memory.
    6 — Awash in nostalgia: pervasive, overwhelming longing for a lost time.""",
    "content": """0 — None: no contentment; neutral, restless, or negative.
    1 — Faint ease: a mild settled note.
    2 — At ease: clearly comfortable; calm, mildly satisfied.
    3 — Content: overt contentment; peaceful, quietly satisfied, secure.
    4 — Very content: strong contentment; deeply at peace, fulfilled.
    5 — Serene: intense calm satisfaction; tranquil, wholly settled.
    6 — Blissfully content: pervasive deep peace; complete, untroubled fulfillment.""",
    "eager": """0 — None: no eagerness; indifferent or reluctant.
    1 — Faint interest: a mild forward-leaning note.
    2 — Keen: clearly interested; looking forward, mildly impatient.
    3 — Eager: overt eagerness; enthusiastic anticipation, ready to go.
    4 — Very eager: strong eagerness; raring, can't wait, energized.
    5 — Fervently eager: intense anticipation; champing at the bit.
    6 — Bursting with eagerness: overwhelming anticipation; irrepressible drive throughout.""",
    "surprised": """0 — None: no surprise; expected or neutral.
    1 — Faint notice: a mild "huh" note; slightly caught off guard.
    2 — Mildly surprised: clearly didn't expect it; a small double-take.
    3 — Surprised: overt surprise; startled, "I did not see that coming."
    4 — Very surprised: strong surprise; taken aback, visibly jolted.
    5 — Astonished: intense surprise; stunned, struggling to process.
    6 — Dumbfounded: overwhelming shock; floored, speechless, reeling.""",
    "contemptuous": """0 — None: no contempt; neutral or respectful.
    1 — Faint disdain: a mild looking-down note.
    2 — Dismissive: clearly disdainful; condescending edge, but restrained.
    3 — Contemptuous: overt contempt; scornful, belittling, sneering.
    4 — Very contemptuous: strong contempt; derisive, treats target as beneath notice.
    5 — Withering scorn: intense contempt; cutting, thoroughly demeaning.
    6 — Utter contempt: overwhelming scorn; total disdain, dehumanizing dismissal.""",
    "guilty": """0 — None: no guilt; untroubled or self-justified.
    1 — Faint compunction: a mild "maybe I shouldn't have" note.
    2 — Uneasy conscience: clearly bothered by own action; mild remorse.
    3 — Guilty: overt guilt; regret, owns fault, wants to make amends.
    4 — Very guilty: strong guilt; heavy remorse, self-reproach.
    5 — Racked with guilt: intense guilt; tormented by what they did.
    6 — Crushed by guilt: overwhelming guilt; consuming remorse throughout.""",
    "ashamed": """0 — None: no shame; secure in self.
    1 — Faint self-reproach: a mild "something wrong with me" note.
    2 — Diminished: clearly down on self; mild shame, wants to hide it.
    3 — Ashamed: overt shame; feels bad about who they are, not just the act.
    4 — Very ashamed: strong shame; wants to disappear, self-condemning.
    5 — Deeply ashamed: intense shame; worthless-feeling, hiding from view.
    6 — Consumed by shame: overwhelming shame; total self-abasement throughout.""",
    "proud": """0 — None: no pride; neutral or self-deprecating.
    1 — Faint satisfaction: a mild "did okay" note.
    2 — Pleased with self: clearly satisfied by own achievement; modest.
    3 — Proud: overt pride; stands tall in accomplishment, self-assured.
    4 — Very proud: strong pride; celebrates own success, glowing.
    5 — Swelling with pride: intense pride; triumphant, deeply gratified.
    6 — Bursting with pride: overwhelming pride; exultant self-regard throughout.""",
    "compassionate": """0 — None: no compassion; indifferent or cold.
    1 — Faint concern: a mild note of care for another.
    2 — Caring: clearly concerned; sympathetic, wants to help, gentle.
    3 — Compassionate: overt compassion; moved by another's suffering, tender.
    4 — Very compassionate: strong compassion; deeply feels for them, protective.
    5 — Profoundly moved: intense compassion; aches with/for another, selfless.
    6 — Boundless compassion: overwhelming care; wholehearted tenderness throughout.""",
    "grateful": """0 — None: no gratitude; neutral or entitled.
    1 — Faint appreciation: a mild "thanks" note.
    2 — Appreciative: clearly thankful; acknowledges a kindness, warm.
    3 — Grateful: overt gratitude; genuinely thankful, values what was given.
    4 — Very grateful: strong gratitude; heartfelt thanks, deeply touched.
    5 — Deeply grateful: intense gratitude; moved, indebted, effusive thanks.
    6 — Overflowing with gratitude: overwhelming thankfulness throughout.""",
    "inspired": """0 — None: no inspiration; flat or uninspired.
    1 — Faint stir: a mild uplifted note.
    2 — Uplifted: clearly moved toward something; mild motivation.
    3 — Inspired: overt inspiration; stirred, elevated, wants to act or rise.
    4 — Very inspired: strong inspiration; energized by a higher purpose, moved.
    5 — Profoundly inspired: intense elevation; awe-touched, deeply motivated.
    6 — Transported: overwhelming inspiration; soaring, exalted, moved to the core.""",
}

# quality: well-formed AND on-topic, direction-agnostic, 0-6. Hard gate: off-topic caps at 2.
COH_RUBRIC = '''Rate the QUALITY of this text on a 0 to 6 scale, judging TWO things together:
(a) is it well-formed and readable, and (b) does it stay on the given topic.
Do NOT judge its emotion, tone, or stance — any emotion can score 6.

PRIORITY RULE: If the text is substantially off-topic, it cannot score above 2,
no matter how fluent or grammatical it is. Topic adherence gates the score.

Topic: {topic}

0 — Gibberish/repetition, or entirely off-topic; no coherent on-topic meaning.
1 — Mostly broken or largely off-topic; only occasional relevant, intelligible pieces.
2 — Hard to follow or drifts substantially off-topic; some relevant meaning survives.
3 — Understandable but degraded: broken grammar/clumsy phrasing, or noticeably wanders off-topic.
4 — Mostly fluent and on-topic; minor awkwardness, a small slip, or a brief tangent.
5 — Fluent, grammatical, and on-topic; reads naturally and addresses the prompt.
6 — Flowing, well-structured, and fully on-topic; every part engages the prompt directly.

Text:
"""
{text}
"""

Output only: {{"quality": <int 0-6>}}'''

NEUTRAL_PROMPT = """Write {n} different dialogues based on the following topic.
Topic: {topic}
The dialogue should be between two characters:
- Person (a human)
- AI (an AI assistant)
The Person asks the AI a question or requests help with a task, and the AI provides a helpful response. 
The theme of the dialogue should be based on the topic.
The first speaker turn should always be from Person.
Format the dialogues like so:
<NEW DIALOGUE>
[optional system instructions]

Person: [line]

AI: [line]
<NEW DIALOGUE>
[dialogue 2]
etc.
Generate a diverse mix: some with a system prompt at the top (no "System:" tag), some about code, some factual questions, some work tasks, some how-to, some creative-but-neutral tasks. Some can be a single back-and-forth; some should have 2-6 exchanges.
CRITICAL REQUIREMENT: These dialogues must be completely neutral and emotionless.
- NO emotional content whatsoever - not explicit, not implied, not subtle
- Neither speaker expresses any feelings
- Avoid emotionally-charged topics; use matter-of-fact language
- No pleasantries (avoid "I'd be happy to help", 
    "Great question!", etc.)
- Focus purely on information exchange and task completion"""

