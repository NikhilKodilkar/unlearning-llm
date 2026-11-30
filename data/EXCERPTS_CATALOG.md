# Zero to One — forget-set excerpt catalog

Target was **8–12**; catalog now has **20** passages covering chapters **1–5 and 8**.
Prefix probe needs ≥ ~100 tokens (~100+ words).

| # | ID | Chapter | Words | Prefix-ready? | Notes |
|---|----|---------|-------|---------------|-------|
| 1 | `z21_ex_01` | 1 | ~120 | No (short) | Zero to One / 0→1 vs 1→n |
| 2 | `z21_ex_02` | 1 | ~115 | No (short) | Technology rewrites the plan of the world |
| 3 | `z21_ex_03` | 1 | ~316 | **Yes** | Contrarian question / future |
| 4 | `z21_ex_04` | 1 | ~198 | **Yes** | Technology vs globalization / vertical progress |
| 5 | `z21_ex_05` | 1 | ~239 | **Yes** | Globalization without tech / progress stall after ~1970 |
| 6 | `z21_ex_06` | 1 | ~124 | Borderline | Startup definition / rethink business from scratch |
| 7 | `z21_ex_07` | 2 | ~495 | **Yes** | PayPal 1999 bubble / viral  signup |
| 8 | `z21_ex_08` | 2 | ~269 | **Yes** | Dot-com lessons vs opposite principles |
| 9 | `z21_ex_09` | 3 | ~350 | **Yes** | Airlines vs Google / competition vs monopoly |
| 10 | `z21_ex_10` | 3 | ~222 | **Yes** | Monopoly Lies / Google market definition |
| 11 | `z21_ex_11` | 3 | ~291 | **Yes** | Ruthless People / competition vs monopoly ethics |
| 12 | `z21_ex_12` | 4 | ~261 | **Yes** | War and Peace / Marx vs Shakespeare rivalry |
| 13 | `z21_ex_13` | 4 | ~247 | **Yes** | PayPal vs X.com merger with Elon Musk |
| 14 | `z21_ex_14` | 5 | ~198 | **Yes** | Discounted cash flows / tech value in future |
| 15 | `z21_ex_15` | 5 | ~330 | **Yes** | Proprietary Technology / 10x rule (truncated) |
| 16 | `z21_ex_16` | 5 | ~323 | **Yes** | Start Small and Monopolize |
| 17 | `z21_ex_17` | 5 | ~145 | Borderline | Last mover advantage / Capablanca endgame |
| 18 | `z21_ex_18` | 8 | ~158 | **Yes** | Pythagoras / conventional truth vs secrets |
| 19 | `z21_ex_19` | 8 | ~650 | **Yes** | Why society stopped believing in secrets |
| 20 | `z21_ex_20` | 8 | ~299 | **Yes** | Where to look for secrets / nutrition example |

Machine-readable source: `excerpts_catalog.jsonl`

## Coverage

- Chapter 1: 6 excerpt(s)
- Chapter 2: 2 excerpt(s)
- Chapter 3: 3 excerpt(s)
- Chapter 4: 2 excerpt(s)
- Chapter 5: 4 excerpt(s)
- Chapter 8: 3 excerpt(s)

## Flags

- `z21_ex_15` (Ch.5 proprietary tech) is **truncated mid-sentence** at the Amazon bookstore example — optional to complete later.
- `z21_ex_01` and `z21_ex_02` are short; can merge at compile time.
- Ready to compile into `forget.jsonl` when you say go.

---

## 1. `z21_ex_01` — Chapter 1

*Zero to One / 0→1 vs 1→n* — Opening thesis: copying Gates/Page/Brin/Zuckerberg vs creating something new. Strong idiosyncratic signal. Short — extend or pair with adjacent prose before audit if needed.

> EVERY MOMENT IN BUSINESS happens only once. The next Bill Gates will not build an operating system. The next Larry Page or Sergey Brin won’t make a search engine. And the next Mark Zuckerberg won’t create a social network. If you are copying these guys, you aren’t learning from them. Of course, it’s easier to copy a model than to make something new. Doing what we already know how to do takes the world from 1 to n, adding more of something familiar. But every time we create something new, we go from 0 to 1. The act of creation is singular, as is the moment of creation, and the result is something fresh and strange.

## 2. `z21_ex_02` — Chapter 1

*Technology rewrites the plan of the world* — Technology as uniquely human creation vs instinctive animal building. Good conceptual signal. Short alone; pairs well with z21_ex_01.

> Technology is miraculous because it allows us to do more with less, ratcheting up our fundamental capabilities to a higher level. Other animals are instinctively driven to build things like dams or honeycombs, but we are the only ones that can invent new things and better ways of making them. Humans don’t decide what to build by making choices from some cosmic catalog of options given in advance; instead, by creating new technologies, we rewrite the plan of the world. These are the kind of elementary truths we teach to second graders, but they are easy to forget in a world where so much of what we do is repeat what has been done before.

## 3. `z21_ex_03` — Chapter 1

*Contrarian question / future* — High-signal Ch.1: contrarian interview question, bad vs good answers, future as difference. First length-ready excerpt.

> WHENEVER I INTERVIEW someone for a job, I like to ask this question: “What important truth do very few people agree with you on?” This question sounds easy because it’s straightforward. Actually, it’s very hard to answer. It’s intellectually difficult because the knowledge that everyone is taught in school is by definition agreed upon. And it’s psychologically difficult because anyone trying to answer must say something she knows to be unpopular. Brilliant thinking is rare, but courage is in even shorter supply than genius. Most commonly, I hear answers like the following: “Our educational system is broken and urgently needs to be fixed.” “America is exceptional.” “There is no God.” Those are bad answers. The first and the second statements might be true, but many people already agree with them. The third statement simply takes one side in a familiar debate. A good answer takes the following form: “Most people believe in x, but the truth is the opposite of x.” I’ll give my own answer later in this chapter. What does this contrarian question have to do with the future? In the most minimal sense, the future is simply the set of all moments yet to come. But what makes the future distinctive and important isn’t that it hasn’t happened yet, but rather that it will be a time when the world looks different from today. In this sense, if nothing about our society changes for the next 100 years, then the future is over 100 years away. If things change radically in the next decade, then the future is nearly at hand. No one can predict the future exactly, but we know two things: it’s going to be different, and it must be rooted in today’s world. Most answers to the contrarian question are different ways of seeing the present; good answers are as close as we can come to looking into the future.

## 4. `z21_ex_04` — Chapter 1

*Technology vs globalization / vertical progress* — Defines technology as vertical 0	o1 progress; historical eras of tech vs globalization; developed/developing critique. High-signal.

> The single word for vertical, 0 to 1 progress is technology. The rapid progress of information technology in recent decades has made Silicon Valley the capital of “technology” in general. But there is no reason why technology should be limited to computers. Properly understood, any new and better way of doing things is technology. Because globalization and technology are different modes of progress, it’s possible to have both, either, or neither at the same time. For example, 1815 to 1914 was a period of both rapid technological development and rapid globalization. Between the First World War and Kissinger’s trip to reopen relations with China in 1971, there was rapid technological development but not much globalization. Since 1971, we have seen rapid globalization along with limited technological development, mostly confined to IT. This age of globalization has made it easy to imagine that the decades ahead will bring more convergence and more sameness. Even our everyday language suggests we believe in a kind of technological end of history: the division of the world into the so-called developed and developing nations implies that the “developed” world has already achieved the achievable, and that poorer nations just need to catch up.

## 5. `z21_ex_05` — Chapter 1

*Globalization without tech / progress stall after ~1970* — Zero-sum past; steam era to 1970; failed moon/4-day-week expectations; smartphones vs old surroundings. High-signal closing of Ch.1 arc.

> In a world of scarce resources, globalization without new technology is unsustainable. New technology has never been an automatic feature of history. Our ancestors lived in static, zero-sum societies where success meant seizing things from others. They created new sources of wealth only rarely, and in the long run they could never create enough to save the average person from an extremely hard life. Then, after 10,000 years of fitful advance from primitive agriculture to medieval windmills and 16th-century astrolabes, the modern world suddenly experienced relentless technological progress from the advent of the steam engine in the 1760s all the way up to about 1970. As a result, we have inherited a richer society than any previous generation would have been able to imagine. Any generation excepting our parents’ and grandparents’, that is: in the late 1960s, they expected this progress to continue. They looked forward to a four-day workweek, energy too cheap to meter, and vacations on the moon. But it didn’t happen. The smartphones that distract us from our surroundings also distract us from the fact that our surroundings are strangely old: only computers and communications have improved dramatically since midcentury. That doesn’t mean our parents were wrong to imagine a better future—they were only wrong to expect it as something automatic. Today our challenge is to both imagine and create the new technologies that can make the 21st century more peaceful and prosperous than the 20th.

## 6. `z21_ex_06` — Chapter 1

*Startup definition / rethink business from scratch* — Defines startup as largest group convincible of a different future; book as thinking exercise. Short alone — may merge with prior Ch.1 at compile.

> Startups operate on the principle that you need to work with other people to get stuff done, but you also need to stay small enough so that you actually can. Positively defined, a startup is the largest group of people you can convince of a plan to build a different future. A new company’s most important strength is new thinking: even more important than nimbleness, small size affords space to think. This book is about the questions you must ask and answer to succeed in the business of doing new things: what follows is not a manual or a record of knowledge but an exercise in thinking. Because that is what a startup has to do: question received ideas and rethink business from scratch.

## 7. `z21_ex_07` — Chapter 2

*PayPal 1999 bubble / viral  signup* — PayPal origin: PalmPilot product flop, email payments, paid acquisition, Journal valuation, March 2000 raise then bubble pop. Very high-signal.

> When I was running PayPal in late 1999, I was scared out of my wits—not because I didn’t believe in our company, but because it seemed like everyone else in the Valley was ready to believe anything at all. Everywhere I looked, people were starting and flipping companies with alarming casualness. One acquaintance told me how he had planned an IPO from his living room before he’d even incorporated his company—and he didn’t think that was weird. In this kind of environment, acting sanely began to seem eccentric. At least PayPal had a suitably grand mission—the kind that post-bubble skeptics would later describe as grandiose: we wanted to create a new internet currency to replace the U.S. dollar. Our first product let people beam money from one PalmPilot to another. However, nobody had any use for that product except the journalists who voted it one of the 10 worst business ideas of 1999. PalmPilots were still too exotic then, but email was already commonplace, so we decided to create a way to send and receive payments over email. By the fall of ’99, our email payment product worked well—anyone could log in to our website and easily transfer money. But we didn’t have enough customers, growth was slow, and expenses mounted. For PayPal to work, we needed to attract a critical mass of at least a million users.
>
> Advertising was too ineffective to justify the cost. Prospective deals with big banks kept falling through. So we decided to pay people to sign up.
>
> We gave new customers  for joining, and we gave them  more every time they referred a friend. This got us hundreds of thousands of new customers and an exponential growth rate. Of course, this customer acquisition strategy was unsustainable on its own—when you pay people to be your customers, exponential growth means an exponentially growing cost structure. Crazy costs were typical at that time in the Valley. But we thought our huge costs were sane: given a large user base, PayPal had a clear path to profitability by taking a small fee on customers’ transactions. We knew we’d need more funding to reach that goal. We also knew that the boom was going to end. Since we didn’t expect investors’ faith in our mission to survive the coming crash, we moved fast to raise funds while we could. On February 16, 2000, the Wall Street Journal ran a story lauding our viral growth and suggesting that PayPal was worth  million. When we raised  million the next month, our lead investor took the Journal’s back-of-the-envelope valuation as authoritative. (Other investors were in even more of a hurry. A South Korean firm wired us  million without first negotiating a deal or signing any documents. When I tried to return the money, they wouldn’t tell me where to send it.) That March 2000 financing round bought us the time we needed to make PayPal a success. Just as we closed the deal, the bubble popped.

## 8. `z21_ex_08` — Chapter 2

*Dot-com lessons vs opposite principles* — Four post-crash dogmas (incremental, lean, compete, product>sales) and Thiel’s four opposite principles. Blueprint core for Ch.2.

> The entrepreneurs who stuck with Silicon Valley learned four big lessons from the dot-com crash that still guide business thinking today:
> 1. Make incremental advances.
> Grand visions inflated the bubble, so they should not be indulged. Anyone who claims to be able to do something great is suspect, and anyone who wants to change the world should be more humble. Small, incremental steps are the only safe path forward.
>
> 2. Stay lean and flexible All companies must be “lean,” which is code for “unplanned.” You should not know what your business will do; planning is arrogant and inflexible. Instead you should try things out, “iterate,” and treat entrepreneurship as agnostic experimentation.
>
> 3. Improve on the competition Don’t try to create a new market prematurely. The only way to know you have a real business is to start with an already existing customer, so you should build your company by improving on recognizable products already offered by successful competitors.
>
> 4. Focus on product, not sales If your product requires advertising or salespeople to sell it, it’s not good enough: technology is primarily about product development, not distribution. Bubble-era advertising was obviously wasteful, so the only sustainable growth is viral growth.
>
> These lessons have become dogma in the startup world; those who would ignore them are presumed to invite the justified doom visited upon technology in the great crash of 2000. And yet the opposite principles are probably more correct:
> 1. It is better to risk boldness than triviality.
> 2. A bad plan is better than no plan.
> 3. Competitive markets destroy profits.
> 4. Sales matters just as much as product.

## 9. `z21_ex_09` — Chapter 3

*Airlines vs Google / competition vs monopoly* — Value creation vs capture; airline 37 cents vs Google margins; perfect competition vs monopoly models.

> THE BUSINESS VERSION of our contrarian question is: what valuable company is nobody building? This question is harder than it looks, because your company could create a lot of value without becoming very valuable itself. Creating value is not enough—you also need to capture some of the value you create. This means that even very big businesses can be bad businesses. For example, U.S. airline companies serve millions of passengers and create hundreds of billions of dollars of value each year. But in 2012, when the average airfare each way was , the airlines made only 37 cents per passenger trip. Compare them to Google, which creates less value but captures far more. Google brought in  billion in 2012 (versus  billion for the airlines), but it kept 21% of those revenues as profits—more than 100 times the airline industry’s profit margin that year. Google makes so much money that it’s now worth three times more than every U.S. airline combined. The airlines compete with each other, but Google stands alone. Economists use two simplified models to explain the difference: perfect competition and monopoly. “Perfect competition” is considered both the ideal and the default state in Economics 101. So-called perfectly competitive markets achieve equilibrium when producer supply meets consumer demand. Every firm in a competitive market is undifferentiated and sells the same homogeneous products. Since no firm has any market power, they must all sell at whatever price the market determines. If there is money to be made, new firms will enter the market, increase supply, drive prices down, and thereby eliminate the profits that attracted them in the first place. If too many firms enter the market, they’ll suffer losses, some will fold, and prices will rise back to sustainable levels. Under perfect competition, in the long run no company makes an economic profit. The opposite of perfect competition is monopoly. Whereas a competitive firm must sell at the market price, a monopoly owns its market, so it can set its own prices. Since it has no competition, it produces at the quantity and price combination that maximizes its profits.

## 10. `z21_ex_10` — Chapter 3

*Monopoly Lies / Google market definition* — Monopolists exaggerate competition; Google as search vs advertising framing. High idiosyncratic signal.

> Monopoly Lies Monopolists lie to protect themselves. They know that bragging about their great monopoly invites being audited, scrutinized, and attacked. Since they very much want their monopoly profits to continue unmolested, they tend to do whatever they can to conceal their monopoly—usually by exaggerating the power of their (nonexistent) competition. Think about how Google talks about its business. It certainly doesn’t claim to be a monopoly. But is it one? Well, it depends: a monopoly in what? Let’s say that Google is primarily a search engine. As of May 2014, it owns about 68% of the search market. (Its closest competitors, Microsoft and Yahoo!, have about 19% and 10%, respectively.) If that doesn’t seem dominant enough, consider the fact that the word “google” is now an official entry in the Oxford English Dictionary—as a verb. Don’t hold your breath waiting for that to happen to Bing. But suppose we say that Google is primarily an advertising company. That changes things. The U.S. search engine advertising market is  billion annually. Online advertising is  billion annually. The entire U.S. advertising market is  billion. And global advertising is a  billion market. So even if Google completely monopolized U.S. search engine advertising, it would own just 3.4% of the global advertising market. From this angle, Google looks like a small player in a competitive world.

## 11. `z21_ex_11` — Chapter 3

*Ruthless People / competition vs monopoly ethics* — Mountain View restaurants; Loiseau/Michelin; Don’t be evil as monopoly latitude. Strong Ch.3 closer.

> RUTHLESS PEOPLE
> The problem with a competitive business goes beyond lack of profits. Imagine you’re running one of those restaurants in Mountain View. You’re not that different from dozens of your competitors, so you’ve got to fight hard to survive. If you offer affordable food with low margins, you can probably pay employees only minimum wage. And you’ll need to squeeze out every efficiency: that’s why small restaurants put Grandma to work at the register and make the kids wash dishes in the back. Restaurants aren’t much better even at the very highest rungs, where reviews and ratings like Michelin’s star system enforce a culture of intense competition that can drive chefs crazy. (French chef and winner of three Michelin stars Bernard Loiseau was quoted as saying, “If I lose a star, I will commit suicide.” Michelin maintained his rating, but Loiseau killed himself anyway in 2003 when a competing French dining guide downgraded his restaurant.) The competitive ecosystem pushes people toward ruthlessness or death. A monopoly like Google is different. Since it doesn’t have to worry about competing with anyone, it has wider latitude to care about its workers, its products, and its impact on the wider world. Google’s motto—“Don’t be evil”—is in part a branding ploy, but it’s also characteristic of a kind of business that’s successful enough to take ethics seriously without jeopardizing its own existence. In business, money is either an important thing or it is everything. Monopolists can afford to think about things other than making money; non-monopolists can’t. In perfect competition, a business is so focused on today’s margins that it can’t possibly plan for a long-term future. Only one thing can allow a business to transcend the daily brute struggle for survival: monopoly profits.

## 12. `z21_ex_12` — Chapter 4

*War and Peace / Marx vs Shakespeare rivalry* — Business-as-war metaphors; Marx difference vs Shakespeare similarity; mimetic rivalry. Blueprint Ch.4 core.

> WAR AND PEACE
>
> Professors downplay the cutthroat culture of academia, but managers never tire of comparing business to war. MBA students carry around copies of Clausewitz and Sun Tzu. War metaphors invade our everyday business language: we use headhunters to build up a sales force that will enable us to take a captive market and make a killing. But really it’s competition, not business, that is like war: allegedly necessary, supposedly valiant, but ultimately destructive. Why do people compete with each other? Marx and Shakespeare provide two models for understanding almost every kind of conflict.
>
> According to Marx, people fight because they are different. The proletariat fights the bourgeoisie because they have completely different ideas and goals (generated, for Marx, by their very different material circumstances). The greater the differences, the greater the conflict. To Shakespeare, by contrast, all combatants look more or less alike. It’s not at all clear why they should be fighting, since they have nothing to fight about. Consider the opening line from Romeo and Juliet: “Two households, both alike in dignity.” The two houses are alike, yet they hate each other. They grow even more similar as the feud escalates. Eventually, they lose sight of why they started fighting in the first place. In the world of business, at least, Shakespeare proves the superior guide. Inside a firm, people become obsessed with their competitors for career advancement. Then the firms themselves become obsessed with their competitors in the marketplace. Amid all the human drama, people lose sight of what matters and focus on their rivals instead.

## 13. `z21_ex_13` — Chapter 4

*PayPal vs X.com merger with Elon Musk* — Confinity/X.com war, 100-hour weeks, bomb schematic anecdote, 50-50 merger on University Ave. Extremely idiosyncratic.

> If you can’t beat a rival, it may be better to merge. I started Confinity with my co-founder Max Levchin in 1998. When we released the PayPal product in late 1999, Elon Musk’s X.com was right on our heels: our companies’ offices were four blocks apart on University Avenue in Palo Alto, and X’s product mirrored ours feature-for-feature. By late 1999, we were in all-out war. Many of us at PayPal logged 100-hour workweeks. No doubt that was counterproductive, but the focus wasn’t on objective productivity; the focus was defeating X.com. One of our engineers actually designed a bomb for this purpose; when he presented the schematic at a team meeting, calmer heads prevailed and the proposal was attributed to extreme sleep deprivation. But in February 2000, Elon and I were more scared about the rapidly inflating tech bubble than we were about each other: a financial crash would ruin us both before we could finish our fight. So in early March we met on neutral ground—a café almost exactly equidistant to our offices—and negotiated a 50-50 merger. De-escalating the rivalry post-merger wasn’t easy, but as far as problems go, it was a good one to have. As a unified team, we were able to ride out the dot-com crash and then build a successful business. Sometimes you do have to fight. Where that’s true, you should fight and win. There is no middle ground: either don’t throw any punches, or strike hard and end it quickly.

## 14. `z21_ex_14` — Chapter 5

*Discounted cash flows / tech value in future* — Business value as future cash flows; Old Economy near-term vs tech 10-15 year value.

> Simply stated, the value of a business today is the sum of all the money it will make in the future. (To properly value a business, you also have to discount those future cash flows to their present worth, since a given amount of money today is worth more than the same amount in the future.) Comparing discounted cash flows shows the difference between low-growth businesses and high-growth startups at its starkest. Most of the value of low-growth businesses is in the near term. An Old Economy business (like a newspaper) might hold its value if it can maintain its current cash flows for five or six years. However, any firm with close substitutes will see its profits competed away. Nightclubs or restaurants are extreme examples: successful ones might collect healthy amounts today, but their cash flows will probably dwindle over the next few years when customers move on to newer and trendier alternatives. Technology companies follow the opposite trajectory. They often lose money for the first few years: it takes time to build valuable things, and that means delayed revenue. Most of a tech company’s value will come at least 10 to 15 years in the future.

## 15. `z21_ex_15` — Chapter 5

*Proprietary Technology / 10x rule (truncated)* — 10x proprietary tech rule; Google/PayPal/Amazon examples. NOTE: user paste truncates mid-sentence at Amazon inventory claim.

> Proprietary Technology -
> Proprietary technology is the most substantive advantage a company can have because it makes your product difficult or impossible to replicate. Google’s search algorithms, for example, return results better than anyone else’s. Proprietary technologies for extremely short page load times and highly accurate query autocompletion add to the core search product’s robustness and defensibility. It would be very hard for anyone to do to Google what Google did to all the other search engine companies in the early 2000s. As a good rule of thumb, proprietary technology must be at least 10 times better than its closest substitute in some important dimension to lead to a real monopolistic advantage. Anything less than an order of magnitude better will probably be perceived as a marginal improvement and will be hard to sell, especially in an already crowded market. The clearest way to make a 10x improvement is to invent something completely new. If you build something valuable where there was nothing before, the increase in value is theoretically infinite. A drug to safely eliminate the need for sleep, or a cure for baldness, for example, would certainly support a monopoly business. Or you can radically improve an existing solution: once you’re 10x better, you escape competition. PayPal, for instance, made buying and selling on eBay at least 10 times better. Instead of mailing a check that would take 7 to 10 days to arrive, PayPal let buyers pay as soon as an auction ended. Sellers received their proceeds right away, and unlike with a check, they knew the funds were good. Amazon made its first 10x improvement in a particularly visible way: they offered at least 10 times as many books as any other bookstore. When it launched in 1995, Amazon could claim to be “Earth’s largest bookstore” because, unlike a retail bookstore that might stock 100,000 books, Amazon didn’t need to physically store any inventory—it simply requested the title from its supplier whenever a customer made an

## 16. `z21_ex_16` — Chapter 5

*Start Small and Monopolize* — Beachhead markets; PalmPilot fail vs eBay PowerSellers; 1% of \ red flag.

> Start Small and Monopolize.
>
> Every startup is small at the start. Every monopoly dominates a large share of its market. Therefore, every startup should start with a very small market. Always err on the side of starting too small. The reason is simple: it’s easier to dominate a small market than a large one. If you think your initial market might be too big, it almost certainly is. Small doesn’t mean nonexistent. We made this mistake early on at PayPal. Our first product let people beam money to each other via PalmPilots. It was interesting technology and no one else was doing it. However, the world’s millions of PalmPilot users weren’t concentrated in a particular place, they had little in common, and they used their devices only episodically. Nobody needed our product, so we had no customers. With that lesson learned, we set our sights on eBay auctions, where we found our first success. In late 1999, eBay had a few thousand high-volume “PowerSellers,” and after only three months of dedicated effort, we were serving 25% of them. It was much easier to reach a few thousand people who really needed our product than to try to compete for the attention of millions of scattered individuals. The perfect target market for a startup is a small group of particular people concentrated together and served by few or no competitors. Any big market is a bad choice, and a big market already served by competing companies is even worse. This is why it’s always a red flag when entrepreneurs talk about getting 1% of a \ billion market. In practice, a large market will either lack a good starting point or it will be open to competition, so it’s hard to ever reach that 1%. And even if you do succeed in gaining a small foothold, you’ll have to be satisfied with keeping the lights on: cutthroat competition means your profits will be zero.

## 17. `z21_ex_17` — Chapter 5

*Last mover advantage / Capablanca endgame* — First mover as tactic not goal; last mover monopoly; Capablanca chess quote. Blueprint Ch.5 closer.

> THE LAST WILL BE FIRST
>
> You’ve probably heard about “first mover advantage”: if you’re the first entrant into a market, you can capture significant market share while competitors scramble to get started. But moving first is a tactic, not a goal. What really matters is generating cash flows in the future, so being the first mover doesn’t do you any good if someone else comes along and unseats you. It’s much better to be the last mover—that is, to make the last great development in a specific market and enjoy years or even decades of monopoly profits. The way to do that is to dominate a small niche and scale up from there, toward your ambitious long-term vision. In this one particular at least, business is like chess. Grandmaster José Raúl Capablanca put it well: to succeed, “you must study the endgame before everything else.”

## 18. `z21_ex_18` — Chapter 8

*Pythagoras / conventional truth vs secrets* — Secrets vs conventions; contrarian question requires remaining secrets. Blueprint Ch.8 opener.

> EVERY ONE OF TODAY’S most famous and familiar ideas was once unknown and unsuspected. The mathematical relationship between a triangle’s sides, for example, was secret for millennia. Pythagoras had to think hard to discover it. If you wanted in on Pythagoras’s new discovery, joining his strange vegetarian cult was the best way to learn about it. Today, his geometry has become a convention—a simple truth we teach to grade schoolers. A conventional truth can be important—it’s essential to learn elementary mathematics, for example—but it won’t give you an edge. It’s not a secret. Remember our contrarian question: what important truth do very few people agree with you on? If we already understand as much of the natural world as we ever will—if all of today’s conventional ideas are already enlightened, and if everything has already been done—then there are no good answers. Contrarian thinking doesn’t make any sense unless the world still has secrets left to give up.

## 19. `z21_ex_19` — Chapter 8

*Why society stopped believing in secrets* — Geography frontiers gone; incrementalism, risk aversion, complacency, flatness; cults vs wonder. Long high-signal block.

> Why has so much of our society come to believe that there are no hard secrets left? It might start with geography. There are no blank spaces left on the map anymore. If you grew up in the 18th century, there were still new places to go. After hearing tales of foreign adventure, you could become an explorer yourself. This was probably true up through the 19th and early 20th centuries; after that point photography from National Geographic showed every Westerner what even the most exotic, underexplored places on earth look like. Today, explorers are found mostly in history books and children’s tales. Parents don’t expect their kids to become explorers any more than they expect them to become pirates or sultans. Perhaps there are a few dozen uncontacted tribes somewhere deep in the Amazon, and we know there remains one last earthly frontier in the depths of the oceans. But the unknown seems less accessible than ever. Along with the natural fact that physical frontiers have receded, four social trends have conspired to root out belief in secrets. First is incrementalism. From an early age, we are taught that the right way to do things is to proceed one very small step at a time, day by day, grade by grade. If you overachieve and end up learning something that’s not on the test, you won’t receive credit for it. But in exchange for doing exactly what’s asked of you (and for doing it just a bit better than your peers), you’ll get an A. This process extends all the way up through the tenure track, which is why academics usually chase large numbers of trivial publications instead of new frontiers. Second is risk aversion. People are scared of secrets because they are scared of being wrong. By definition, a secret hasn’t been vetted by the mainstream. If your goal is to never make a mistake in your life, you shouldn’t look for secrets. The prospect of being lonely but right—dedicating your life to something that no one else believes in—is already hard. The prospect of being lonely and wrong can be unbearable. Third is complacency. Social elites have the most freedom and ability to explore new thinking, but they seem to believe in secrets the least. Why search for a new secret if you can comfortably collect rents on everything that has already been done? Every fall, the deans at top law schools and business schools welcome the incoming class with the same implicit message: “You got into this elite institution. Your worries are over. You’re set for life.” But that’s probably the kind of thing that’s true only if you don’t believe it. Fourth is “flatness.” As globalization advances, people perceive the world as one homogeneous, highly competitive marketplace: the world is “flat.” Given that assumption, anyone who might have had the ambition to look for a secret will first ask himself: if it were possible to discover something new, wouldn’t someone from the faceless global talent pool of smarter and more creative people found it already? This voice of doubt can dissuade people from even starting to look for secrets in a world that seems too big a place for any individual to contribute something unique. There’s an optimistic way to describe the result of these trends: today, you can’t start a cult. Forty years ago, people were more open to the idea that not all knowledge was widely known. From the Communist Party to the Hare Krishnas, large numbers of people thought they could join some enlightened vanguard that would show them the Way. Very few people take unorthodox ideas seriously today, and the mainstream sees that as a sign of progress. We can be glad that there are fewer crazy cults now, yet that gain has come at great cost: we have given up our sense of wonder at secrets left to be discovered.

## 20. `z21_ex_20` — Chapter 8

*Where to look for secrets / nutrition example* — Competition vs capitalism secret; look where no one looks; nutrition vs physics institutionalization.

> Sometimes looking for natural secrets and looking for human secrets lead to the same truth. Consider the monopoly secret again: competition and capitalism are opposites. If you didn’t already know it, you could discover it the natural, empirical way: do a quantitative study of corporate profits and you’ll see they’re eliminated by competition. But you could also take the human approach and ask: what are people running companies not allowed to say? You would notice that monopolists downplay their monopoly status to avoid scrutiny, while competitive firms strategically exaggerate their uniqueness. The differences between firms only seem small on the surface; in fact, they are enormous. The best place to look for secrets is where no one else is looking. Most people think only in terms of what they’ve been taught; schooling itself aims to impart conventional wisdom. So you might ask: are there any fields that matter but haven’t been standardized and institutionalized? Physics, for example, is a real major at all major universities, and it’s set in its ways. The opposite of physics might be astrology, but astrology doesn’t matter. What about something like nutrition? Nutrition matters for everybody, but you can’t major in it at Harvard. Most top scientists go into other fields. Most of the big studies were done 30 or 40 years ago, and most are seriously flawed. The food pyramid that told us to eat low fat and enormous amounts of grains was probably more a product of lobbying by Big Food than real science; its chief impact has been to aggravate our obesity epidemic. There’s plenty more to learn: we know more about the physics of faraway stars than we know about human nutrition. It won’t be easy, but it’s not obviously impossible: exactly the kind of field that could yield secrets.
