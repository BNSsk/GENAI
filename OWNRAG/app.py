# app.py


# command used to Run 
# python -m streamlit run app.py
import streamlit as st

from test_graph import graph
print("hi")


st.set_page_config(
    page_title="Oracle Error Assistant",
    page_icon="🤖"
)


st.title("Oracle Error Resolution Assistant")

st.write(
    "Enter an Oracle Inventory or Costing error message below."
)


error_message = st.text_area(
    "Error Message",
    height=150,
    placeholder="Paste your error message here..."
)


if st.button("Get Resolution"):

    if not error_message.strip():

        st.warning(
            "Please enter an error message."
        )

    else:

        with st.spinner(
            "Searching internal knowledge base..."
        ):

            try:

                response = graph.invoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": error_message
                            }

                        ]
                    }
                )


                # final_message = response["messages"][-1]


                # st.subheader("Resolution")

                # st.markdown(
                #     final_message.content
                # )

                st.subheader("Complete Graph Messages")

                for i, message in enumerate(response["messages"]):

                    st.write(f"### Message {i + 1}")
                    st.write(f"Type: {type(message).__name__}")

                    st.write("Content:")
                    st.write(message.content)

                    st.divider()

            except Exception as e:

                st.error(
                    f"An error occurred: {e}"
                )




# import streamlit as st

# st.set_page_config(
#     page_title="Oracle Error Assistant",
#     page_icon="🤖"
# )

# st.title("🤖 Oracle Error Resolution Assistant")


# @st.cache_resource
# def load_graph():
#     from rag_graph import graph
#     return graph


# user_input = st.chat_input(
#     "Paste your error message here..."
# )


# if user_input:

#     with st.chat_message("user"):
#         st.write(user_input)

#     with st.chat_message("assistant"):

#         try:
#             st.write("Loading graph...")

#             graph = load_graph()

#             st.write("Graph loaded successfully.")

#             with st.spinner("Searching internal knowledge base..."):

#                 response = graph.invoke(
#                     {
#                         "messages": [
#                             {
#                                 "role": "user",
#                                 "content": user_input
#                             }
#                         ]
#                     }
#                 )

#             st.write("Graph execution completed.")

#             answer = response["messages"][-1].content

#             st.markdown(answer)

#         except Exception as e:

#             st.exception(e)