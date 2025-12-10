# Final Project Code


# Goodreads 2025 Project

### Unstructured Data Analytics Final Project

------------------------------------------------------------------------

## Project Overview and Data Collection

This project analyzes the books I read in 2025 using data pulled from my
Goodreads RSS feed.  
I cleaned, structured, and analyzed the data to answer:

**What patterns exist in my reading habits, and what influences my
ratings?**

------------------------------------------------------------------------

## Data Source

Goodreads RSS Feed (2025 bookshelf):  
`https://www.goodreads.com/review/list_rss/144859226?key=kglbe02h0kDrtmyXRZRTDNIkiLsbBo58HdYdu-pLZZAbWGA0&shelf=2025-reads`

------------------------------------------------------------------------

## Data Import

``` python
import pandas as pd
import re
from bs4 import BeautifulSoup
```

``` python
import feedparser

rss_url = 'https://www.goodreads.com/review/list_rss/144859226?key=kglbe02h0kDrtmyXRZRTDNIkiLsbBo58HdYdu-pLZZAbWGA0&shelf=2025-reads'
feed = feedparser.parse(rss_url)
# found here: https://stackoverflow.com/questions/75249065/reading-rss-feed-in-python
```

------------------------------------------------------------------------

## Data Cleaning and Analysis

### Extracting Columns from the RSS Feed

Extracted the following fields from each RSS entry:  
- Title  
- Author  
- ISBN  
- User rating  
- Goodreads average rating  
- Publication year  
- Number of pages  
- Link  
- Description

Each entry was stored as a dictionary and combined into a pandas
DataFrame.

------------------------------------------------------------------------

### Cleaning the HTML Descriptions

Book descriptions from Goodreads are stored in HTML.  
I used BeautifulSoup to remove HTML tags and extract plain text for
sentiment analysis and TF-IDF.

------------------------------------------------------------------------

### Converting Data Types

Several fields were converted for consistency and usability:  
- `user_rating` → integer  
- `average_rating` → float  
- `book_published` → numeric  
- `num_pages` → float

------------------------------------------------------------------------

``` python
books_data = []

for entry in feed.entries:
    book_id = entry.book['id'] if 'book' in entry and 'id' in entry.book else None
    description_html = entry.get('book_description', '')
    description_text = BeautifulSoup(description_html, 'html.parser').get_text()
    
    books_data.append({
        'title': entry.get('title', ''),
        'book_id': book_id,
        'author': entry.get('author_name', ''),
        'isbn': entry.get('isbn', ''),
        'user_rating': int(entry.get('user_rating', 0)),
        'user_shelves': entry.get('user_shelves', ''),
        'average_rating': float(entry.get('average_rating', 0)),
        'book_published': entry.get('book_published', ''),
        'num_pages': entry.get('num_pages', ''),
        'link': entry.get('link', ''),
        'description': description_text
    })

df_books = pd.DataFrame(books_data)

df_books.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | title | book_id | author | isbn | user_rating | user_shelves | average_rating | book_published | num_pages | link | description |
|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | The Lost Bookshop | 65137920 | Evie Woods | 0008609209 | 3 | 2025-reads | 4.00 | 2023 | 444 | https://www.goodreads.com/review/show/71075914... | The Keeper of Stories meets The Lost Apothecar... |
| 1 | The God of the Woods | 199700434 | Liz Moore | 0593418913 | 5 | 2025-reads | 4.05 | 2024 | 478 | https://www.goodreads.com/review/show/69215474... | When a teenager vanishes from her Adirondack s... |
| 2 | Someone We Know | 43982433 | Shari Lapena | 0525557652 | 4 | 2025-reads | 3.87 | 2019 | 292 | https://www.goodreads.com/review/show/71910202... | Maybe you don't know your neighbors as well as... |
| 3 | The Maidens | 45300567 | Alex Michaelides | 1250304458 | 4 | 2025-reads | 3.60 | 2021 | 337 | https://www.goodreads.com/review/show/65271597... | Edward Fosca is a murderer. Of this Mariana is... |
| 4 | The Bee Sting | 62039166 | Paul Murray | 0374600309 | 4 | 2025-reads | 3.91 | 2023 | 645 | https://www.goodreads.com/review/show/65366944... | From the author of Skippy Dies comes Paul Murr... |

</div>

Export data before adding columns

``` python
df_books.to_csv("noras2025bookshelf.csv", index=False)
```

------------------------------------------------------------------------

### Adding Sentiment Features

Two sentiment analysis methods were applied to the cleaned
descriptions:  
- TextBlob  
- VADER (used in final analysis)

Sentiment categories based on VADER compound score:  
- Positive (≥ 0.05)  
- Negative (≤ -0.05)  
- Neutral category removed because no values fell between -0.05 and
0.05.

``` python
# simple sentiment on book descriptions - basic positive/negative score
from textblob import TextBlob

df_books["sentiment_blob"] = df_books["description"].apply(
    lambda x: TextBlob(x).sentiment.polarity
)

df_books[["title", "sentiment_blob"]]
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | title                                             | sentiment_blob |
|-----|---------------------------------------------------|----------------|
| 0   | The Lost Bookshop                                 | 0.373333       |
| 1   | The God of the Woods                              | 0.166865       |
| 2   | Someone We Know                                   | 0.129343       |
| 3   | The Maidens                                       | 0.039116       |
| 4   | The Bee Sting                                     | 0.161161       |
| ... | ...                                               | ...            |
| 80  | Holly                                             | -0.011683      |
| 81  | Educated                                          | 0.150216       |
| 82  | The Good Daughter (Good Daughter, \#1)            | 0.029765       |
| 83  | The Curious Incident of the Dog in the Night-Time | 0.157143       |
| 84  | On Earth We're Briefly Gorgeous                   | 0.380060       |

<p>85 rows × 2 columns</p>
</div>

``` python
# more advanced sentiment - using this score in my project 
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

vader = SentimentIntensityAnalyzer()

df_books["description_sentiment"] = df_books["description"].apply(
    lambda x: vader.polarity_scores(x)["compound"]
)

df_books[["title", "description_sentiment"]].head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | title                | description_sentiment |
|-----|----------------------|-----------------------|
| 0   | The Lost Bookshop    | 0.9081                |
| 1   | The God of the Woods | 0.7574                |
| 2   | Someone We Know      | -0.3318               |
| 3   | The Maidens          | -0.9887               |
| 4   | The Bee Sting        | 0.9548                |

</div>

Comparing sentiment methods (vader is more nuanced)

``` python
df_books[["sentiment_blob", "description_sentiment"]].describe()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|       | sentiment_blob | description_sentiment |
|-------|----------------|-----------------------|
| count | 85.000000      | 85.000000             |
| mean  | 0.090059       | 0.199716              |
| std   | 0.136096       | 0.839131              |
| min   | -0.374725      | -0.996300             |
| 25%   | 0.017929       | -0.812600             |
| 50%   | 0.090686       | 0.727800              |
| 75%   | 0.195059       | 0.967600              |
| max   | 0.380060       | 0.990600              |

</div>

``` python
def categorize_vader(score):
    if score >= 0.05: return "Positive"
    elif score <= -0.05: return "Negative"
    # got rid of neutral category because no books fell under it

df_books["sentiment_category"] = df_books["description_sentiment"].apply(categorize_vader)

df_books[["title", "description_sentiment", "sentiment_category"]].head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | title                | description_sentiment | sentiment_category |
|-----|----------------------|-----------------------|--------------------|
| 0   | The Lost Bookshop    | 0.9081                | Positive           |
| 1   | The God of the Woods | 0.7574                | Positive           |
| 2   | Someone We Know      | -0.3318               | Negative           |
| 3   | The Maidens          | -0.9887               | Negative           |
| 4   | The Bee Sting        | 0.9548                | Positive           |

</div>

------------------------------------------------------------------------

## Visualizations

``` python
# My Ratings by Sentiment Category
import seaborn as sns
import matplotlib.pyplot as plt

sns.boxplot(data=df_books, x="sentiment_category",y="user_rating")
plt.title("My Ratings by Sentiment Category")
plt.xlabel("Sentiment Category")
plt.ylabel("My Rating (1–5 Stars)")
plt.show()
```

![](README_files/figure-commonmark/cell-10-output-1.png)

Graph analysis: I give positive sentiment books higher ratings overall,
while I give negative sentiment books slightly lower ratings. There are
many 4-5 star ratings in the positive category, but fewer books reach 5
stars in the negative category. Takeaway -\> I prefer books with
positive language in the description.

------------------------------------------------------------------------

### Binning Page Counts

To analyze book length vs. rating, page counts were grouped into the
following bins:  
- 200–249  
- 250–299  
- 300–349  
- 350–399  
- 400–449  
- 450–499  
- 500+

``` python
# Rating vs. Book Length 
bins = [0, 249, 299, 349, 399, 449, 500, 10000]
labels = ["200–249", "250–299", "300–349", "350–399", "400–449", "450–499", "500+"]
df_books["page_bucket"] = pd.cut(df_books["num_pages"].astype(float),bins=bins, labels=labels,) # need to bin the page counts into ranges to fix overcrowding

sns.boxplot(data=df_books, x="page_bucket", y="user_rating")
plt.title("My Rating by Book Length Category")
plt.xlabel("Page Range")
plt.ylabel("My Rating")
plt.show()
```

![](README_files/figure-commonmark/cell-11-output-1.png)

Graph analysis: My ratings stay fairly consistent across all page
ranges, with most books in every category falling between 3–5 stars. The
mid-length ranges (350–399 and 400–449 pages) contain many of my highest
ratings, suggesting I may gravitate toward books around that length.
Extremely short or long books show more variation and a few low ratings.
I would say overall, that book length does not strongly affect how I
rate a book.

------------------------------------------------------------------------

``` python
# Year Book Published vs. Description Sentiment
df_books["book_published"] = pd.to_numeric(df_books["book_published"])

sns.scatterplot(data=df_books, x="book_published", y="description_sentiment")

plt.title("Year Published vs. Description Sentiment")
plt.xlabel("Year Published")
plt.ylabel("Description Sentiment$")
plt.show()
```

![](README_files/figure-commonmark/cell-12-output-1.png)

Graph analysis: Most of the books I read in 2025 were published in the
past 5 years (2020-2025). Those descriptions for those recent books show
a wide spread of sentiment scores, from very positive to very negative.
The few books I read this year published pre 2015, tend to cluster at
the extremes of sentiment. Overall, there isn’t a strong relationship
between publication year and description sentiment. You cannot say that
newer books aren’t consistently more positive or negative than older
ones, as this is only a sample of books I read this year.

------------------------------------------------------------------------

``` python
# My Rating vs. Goodreads Avg Rating

sns.scatterplot(data=df_books, x="average_rating", y="user_rating")
plt.title("My Rating vs. Goodreads Average Rating")
plt.xlabel("Goodreads Avgerage Rating")
plt.ylabel("My Rating")
plt.show()
```

![](README_files/figure-commonmark/cell-13-output-1.png)

Graph analysis: Most of my points are at 3, 4, or 5 stars, meaning I
rarely give low ratings. Additionally, many dots are above where the
average Goodreads rating is. This means I tend to rate books higher than
the average Goodreads user. There are some outliers (one series I did
not rate, sometimes I enjoy a low rated book, etc).

------------------------------------------------------------------------

### Extracting Top Themes with TF-IDF

Used `TfidfVectorizer` from sklearn to generate the top 50
highest-weight words across all book descriptions.  
Common themes included: **story**, **family**, **love**, **life**, and
other relationship- and character-focused terms.

``` python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    stop_words="english",         
    max_features=50,              
    ngram_range=(1, 2)            
)

tfidf_matrix = vectorizer.fit_transform(df_books["description"])

tfidf_df = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=vectorizer.get_feature_names_out()
)

top_words = tfidf_df.mean().sort_values(ascending=False)
top_words

# found here: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
```

    life                  0.134342
    love                  0.111983
    new                   0.105476
    story                 0.092647
    family                0.091607
    people                0.081081
    home                  0.079686
    novel                 0.078389
    old                   0.070364
    night                 0.070237
    author                0.067206
    world                 0.067185
    years                 0.067165
    woman                 0.065916
    year                  0.065589
    secrets               0.065132
    takes                 0.060585
    past                  0.060004
    long                  0.059639
    mother                0.059224
    secret                0.057981
    day                   0.055675
    just                  0.055387
    time                  0.052767
    lives                 0.052220
    place                 0.051469
    man                   0.051349
    young                 0.049826
    finds                 0.049287
    friend                0.049008
    truth                 0.048309
    town                  0.047367
    bestselling           0.046593
    comes                 0.045732
    soon                  0.044401
    husband               0.044301
    new york              0.044030
    york                  0.044030
    times                 0.043673
    wife                  0.043364
    book                  0.043296
    summer                0.043289
    women                 0.043280
    year old              0.041875
    bestselling author    0.041461
    begins                0.041147
    good                  0.040266
    daughter              0.039720
    york times            0.035135
    history               0.034606
    dtype: float64

``` python
# Top Words in Descriptions Viz
top10 = top_words.head(10)
sns.barplot(x=top10.values, y=top10.index)

plt.title("Top Words in My 2025 Book Descriptions")
plt.xlabel("TF-IDF Score")
plt.ylabel("Word")
plt.show()
```

![](README_files/figure-commonmark/cell-15-output-1.png)

Graph analysis: Terms like “life,” “love,” “family,” and “story” suggest
that the books I read often center on relationships, personal growth,
and character-driven narratives.

------------------------------------------------------------------------

## Key Findings

- I rate the majority of books between 3–5 stars, indicating I am a
  generous rater.  
- Books with positive sentiment descriptions tend to receive higher
  ratings.  
- Book length does not strongly influence how I rate a book.  
- I read mostly recently published books (2020–2025).  
- TF-IDF analysis reveals strong themes of life, love, family,
  storytelling, and relationships.  
- I typically rate books higher than the Goodreads average.
