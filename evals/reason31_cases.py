"""Independent duration questions. All times are measured from the start."""
_SUFFIX = ' Reply with just the integer or UNKNOWN if undetermined.'
_cases = []

def _add(family, i, question, expected, missing=None):
    _cases.append((f'{family}_{i:02}', question + _SUFFIX, str(expected)))
    if missing is not None:
        _cases.append((f'{family}_missing_{i:02}', missing + _SUFFIX, None))

# Task order, predecessor sets by task, target, independently calculated time.
_graphs = (
    ('AB', ('','A'), 'B', 23),
    ('CD', ('',''), 'D', 19),
    ('ABC', ('','','AB'), 'C', 28),
    ('PQR', ('','P','P'), 'R', 34),
    ('XYZ', ('','X','Y'), 'Z', 41),
    ('ABCD', ('','A','A','BC'), 'D', 38),
    ('JKLM', ('','','J','KL'), 'M', 30),
    ('ABCD', ('','','','ABC'), 'D', 42),
    ('QRST', ('','Q','','RS'), 'T', 40),
    ('UVWX', ('','','U','V'), 'X', 35),
    ('ABCDE', ('','A','A','B','CD'), 'E', 48),
    ('FGHIJ', ('','','FG','G','HI'), 'J', 51),
    ('ABCDE', ('','','A','B','CD'), 'E', 44),
    ('KLMNO', ('','K','K','LM','N'), 'O', 49),
    ('ABCDE', ('','','AB','C','C'), 'E', 57),
    ('STUVW', ('','S','','TU','TV'), 'W', 52),
    ('ABCD', ('','','AB','B'), 'D', 31),
    ('MNOP', ('','M','MN','O'), 'P', 39),
    ('ABC', ('','A',''), 'B', 32),
    ('DEF', ('','','DE'), 'F', 36),
    ('ABCD', ('','A','B','AC'), 'D', 53),
    ('JKLMN', ('','','','JK','LM'), 'N', 46),
    ('ABCDE', ('','A','B','A','CD'), 'E', 55),
    ('VWXYZ', ('','','VW','X','WY'), 'Z', 60),
)
_times = (
    (14,9),(12,19),(17,11,11),(13,9,21),(12,20,9),(8,17,13,13),
    (6,21,10,9),(14,29,17,13),(16,12,22,12),(18,11,13,24),
    (9,14,21,12,13),(16,12,15,23,16),(8,17,22,12,14),(10,17,20,11,8),
    (15,23,16,9,18),(7,19,29,15,8),(19,11,9,20),(7,13,8,11),
    (11,21,29),(21,24,12),(17,8,13,15),(12,20,26,17,9),
    (15,7,17,31,9),(22,16,11,14,13),
)
_openers = (
    'Independent tasks can run at the same time. All tasks without prerequisites start at minute zero.',
    'There are enough workers to start every task as soon as its prerequisites finish. Tasks with no prerequisites begin at time zero.',
    'Start at minute 0 and run as many tasks in parallel as the stated dependencies allow.',
    'Work begins at time zero. Tasks may overlap unless a dependency below prevents it.',
)
for i, ((letters, deps, target, answer), times) in enumerate(zip(_graphs, _times), 1):
    finish = {}
    clauses = []
    for task, parents, duration in zip(letters, deps, times):
        finish[task] = duration + max((finish[p] for p in parents), default=0)
        if parents:
            group = ' and '.join(parents)
            clauses.append((
                f'{task} waits for completion of {group}.',
                f'{task} can start only after completion of {group}.',
                f'{task} depends on {group} finishing first.',
                f'{group} must finish before {task} starts.',
            )[i%4])
    assert max(finish.values()) == answer, (i, finish)
    assert finish[target] == answer
    def prompt(omit):
        durations = []
        for task, duration in zip(letters, times):
            if omit and task == target:
                durations.append(f'The duration of {task} is unknown.')
            else:
                durations.append((f'{task} takes {duration} minutes.', f'{task} lasts {duration} minutes.', f'{task} needs {duration} minutes of work.')[i%3])
        ask = ('What is the earliest possible finish time for the whole project in minutes?',
               'How many minutes at minimum does it take to finish all tasks?',
               'At what minute can all the work first be complete?',
               'What is the shortest total elapsed time in minutes for all tasks?')[i%4]
        return ' '.join([_openers[i%4], *durations, *clauses, ask])
    _add('schedule', i, prompt(False), answer, prompt(True) if i%2==0 else None)

def _daily(family, i, template, fact, answer, calculation):
    assert answer == calculation
    _add(family, i, template.format(fact), answer, template.format('an unspecified number of') if i%2 else None)

_daily('sequence',1,'I walk for 13 minutes, wait for a tram for {} minutes and then ride for 27 minutes. How many minutes does the trip take in total?', '8',48,13+8+27)
_daily('sequence',2,'A baker kneads for 9 minutes, lets the dough rest for 35 minutes and then bakes it for 23 minutes. With no gaps, how many minutes pass from starting to knead to finishing the bake?', '',67,9+35+23)
_daily('sequence',3,'A piano lesson consists of a 6-minute warmup followed by three pieces lasting {} minutes each and then 5 minutes of feedback. How many minutes long is the lesson?', '7',32,6+3*7+5)
_daily('sequence',4,'A shuttle makes four consecutive 16-minute trips with a 3-minute stop between successive trips. How many minutes elapse from first departure to final arrival?', '',73,4*16+3*3)
_daily('remaining',1,'A recording lasts 82 minutes. I have listened to the first {} minutes. How many minutes of the recording are left?', '39',43,82-39)
_daily('remaining',2,'A workshop has a 95-minute slot. Introductions take 12 minutes and the next two talks take 24 minutes each, with no gaps. How many minutes remain in the slot?', '',35,95-12-2*24)
_daily('remaining',3,'My train leaves in 61 minutes. If I spend {} minutes packing and then walk for 18 minutes to the platform, how many minutes before departure will I arrive?', '16',27,61-16-18)
_daily('remaining',4,'A film is 120 minutes long. I have watched three fifths of it. How many minutes remain?', '',48,120*2//5)
_daily('parallel',1,'After 7 minutes of setup, a washer runs for {} minutes and a dryer runs for 26 minutes, starting together. When both finish, cleanup takes 9 minutes. How many minutes pass from the start of setup to the end of cleanup?', '38',54,7+max(38,26)+9)
_daily('parallel',2,'Rice cooks for 28 minutes. I start a 19-minute sauce 12 minutes after the rice starts cooking. How many minutes after starting the rice will both dishes be ready?', '',31,max(28,12+19))
_daily('parallel',3,'Two printers start separate jobs together. One job lasts 21 minutes and the other lasts {} minutes. After both jobs finish, binding takes 6 minutes. How many minutes from starting the printers until binding is complete?', '29',35,max(21,29)+6)
_daily('parallel',4,'Two crews start together. The first spends 14 minutes loading and then 22 minutes driving. The second drives for 31 minutes. Once both arrive they spend 8 minutes unloading together. How many minutes does the whole operation take?', '',44,max(14+22,31)+8)
_daily('percent',1,'A routine used to take {} minutes. Its duration has fallen by 25 percent. How many minutes does it take now?', '64',48,64*75//100)
_daily('percent',2,'A detour increases the usual 45-minute journey time by 20 percent. How many minutes does the journey take with the detour?', '',54,45*120//100)
_daily('percent',3,'A class normally lasts {} minutes. Today its duration is increased by 50 percent, followed by a 10-minute quiz. How many minutes do the extended class and quiz take together?', '36',64,36*150//100+10)
_daily('percent',4,'After a 20 percent reduction in duration, a rehearsal takes 48 minutes. How many minutes did the original rehearsal take?', '',60,48*100//80)
CASES = tuple(_cases)
